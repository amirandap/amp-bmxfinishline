"""Feedback loop – stores confirmed bib crops and computes a gallery-based
second-confidence score using colour-histogram similarity.

Workflow
--------
1. When an arrival is confirmed (AUTO_OK / MANUAL_OK) the frontend / backend
   calls ``POST /races/{race_id}/arrivals/{arrival_id}/feedback`` which:
   a. Copies the bib crop to ``data/outputs/{race_id}/feedback/{bib}/``
   b. Computes a compact HSV colour histogram (the *feature vector*).
   c. Persists a ``BibFeedback`` row.
2. During processing ``compute_gallery_confidence`` is called after OCR:
   it compares the current crop against stored exemplars for the same bib and
   returns a cosine-similarity score (0–1).  A high score adds confidence that
   the OCR read the correct bib.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.common import audit, get_arrival_or_404, is_file, race_dir
from app.models import get_db
from app.models.tables import Arrival, BibFeedback

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/races/{race_id}/arrivals/{arrival_id}", tags=["feedback"])


# ── Feature extraction ─────────────────────────────────────────────

def _compute_feature(image: np.ndarray) -> list[float]:
    """Return a compact 192-bin HSV colour histogram as a Python list.

    Bin layout (total = 192, L2-normalised):
      H channel: 90 bins over [0, 180) – full hue wheel at 2° resolution
      S channel: 64 bins over [0, 256) – saturation at ~4-unit resolution
      V channel: 38 bins over [0, 256) – value at ~6.7-unit resolution

    This is lightweight, deterministic, and works without any ML dependencies.
    """
    import cv2

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [90],  [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [64],  [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [38],  [0, 256]).flatten()
    feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat.tolist()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two L2-normalised vectors (0–1)."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return float(np.dot(va, vb))


# ── Gallery matching ───────────────────────────────────────────────

def compute_gallery_confidence(
    image: np.ndarray,
    bib: str,
    race_id: str,
    db: Session,
    exclude_arrival_id: str | None = None,
) -> float | None:
    """Compare a bib crop against stored exemplars for *bib* in this race.

    *image* must be the bib crop: in a whole frame the track and the sky decide the
    histogram, and every rider looks alike.  Pass *exclude_arrival_id* when the crop
    itself may be in the gallery, or it matches itself at ~1.0.

    Returns the mean top-3 cosine similarity (0–1) or ``None`` if no
    exemplars exist yet.
    """
    if image is None or image.size == 0:
        return None
    exemplars = (
        db.query(BibFeedback)
        .filter(BibFeedback.race_id == race_id, BibFeedback.bib == bib)
        .all()
    )
    vectors = [
        ex.feature_vector for ex in exemplars
        if ex.feature_vector and (exclude_arrival_id is None or ex.arrival_id != exclude_arrival_id)
    ]
    if not vectors:
        return None

    query_feat = _compute_feature(image)
    sims = [_cosine_similarity(query_feat, v) for v in vectors if len(v) == len(query_feat)]
    if not sims:
        return None
    sims.sort(reverse=True)
    return round(float(np.mean(sims[:3])), 4)


# ── Crops of an arrival ────────────────────────────────────────────

def _load_bib_crop(arrival: Arrival) -> np.ndarray | None:
    """The bib crop the pipeline saved, else the rider cut out of the crossing frame."""
    import cv2

    if is_file(arrival.bib_crop_path):
        crop = cv2.imread(arrival.bib_crop_path)
        if crop is not None:
            return crop

    if arrival.bbox and len(arrival.bbox) == 4 and is_file(arrival.crossing_frame_path):
        frame = cv2.imread(arrival.crossing_frame_path)
        if frame is not None:
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = (int(round(v)) for v in arrival.bbox)
            crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            if crop.size:
                return crop
    return None


def _save_exemplar(race_id: str, arrival_id: str, bib: str, crop: np.ndarray) -> str | None:
    """Write the crop under the bib's folder.  Returns its path, or None on failure."""
    import cv2

    # Bibs are free text; as a folder name "../.." would leave the race folder
    folder = race_dir(race_id) / "feedback" / re.sub(r"[^A-Za-z0-9_-]", "_", bib)
    path = str(folder / f"{arrival_id}.jpg")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        saved = cv2.imwrite(path, crop)  # returns False when it can't write
    except (OSError, cv2.error) as exc:
        logger.error("Could not save feedback crop %s: %s", path, exc)
        saved = False
    return path if saved else None


def _exemplars_of(db: Session, arrival_ids: Iterable[str]) -> list[BibFeedback]:
    return db.query(BibFeedback).filter(BibFeedback.arrival_id.in_(list(arrival_ids))).all()


def delete_file(path: str | None) -> None:
    if path:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not delete %s: %s", path, exc)


def drop_feedback(db: Session, arrival_ids: Iterable[str]) -> None:
    """Take arrivals out of the gallery.  The caller commits."""
    for path in drop_feedback_rows(db, arrival_ids):
        delete_file(path)


def drop_feedback_rows(db: Session, arrival_ids: Iterable[str]) -> list[str]:
    """Like ``drop_feedback``, but returns the crop files for a caller that may roll back."""
    rows = _exemplars_of(db, arrival_ids)
    for row in rows:
        db.delete(row)
    return [row.crop_path for row in rows if row.crop_path]


def follow_bib_change(db: Session, arrival: Arrival) -> None:
    """After ``arrival.bib`` changed: relabel its exemplar and rescore it.

    An exemplar left under the old bib teaches the gallery that this rider is
    somebody else.  The caller commits.
    """
    if not arrival.bib:
        drop_feedback(db, [arrival.id])
        arrival.gallery_confidence = None
        return

    crop = _load_bib_crop(arrival)
    for row in _exemplars_of(db, [arrival.id]):
        row.bib = arrival.bib
        if crop is not None:
            # A full disk must not stop somebody from correcting a bib
            path = _save_exemplar(arrival.race_id, arrival.id, arrival.bib, crop)
            if path and path != row.crop_path:
                delete_file(row.crop_path)
                row.crop_path = path
    arrival.gallery_confidence = None if crop is None else compute_gallery_confidence(
        crop, arrival.bib, arrival.race_id, db, exclude_arrival_id=arrival.id,
    )


# ── Endpoint ───────────────────────────────────────────────────────

@router.post("/feedback", status_code=201, summary="Confirm a bib match and add to gallery")
def submit_feedback(
    race_id: str,
    arrival_id: str,
    db: Session = Depends(get_db),
):
    """Confirm the bib on an arrival and add its crop to the gallery.

    Must be called after setting the arrival to ``MANUAL_OK`` or ``AUTO_OK``.
    The endpoint:
    - takes the bib crop saved by the pipeline (else the rider's box from the
      crossing frame)
    - computes a feature vector
    - saves the crop to ``data/outputs/{race_id}/feedback/{bib}/``
    - persists a ``BibFeedback`` row
    - updates ``arrival.gallery_confidence`` with its similarity to the *other*
      exemplars of the bib (null while there are none)
    """
    arrival = get_arrival_or_404(db, race_id, arrival_id)

    if not arrival.bib:
        raise HTTPException(400, "Arrival has no bib set – confirm the bib first")

    if arrival.status not in ("AUTO_OK", "MANUAL_OK"):
        raise HTTPException(
            400,
            "Only confirmed arrivals (AUTO_OK / MANUAL_OK) can be used as feedback",
        )

    crop = _load_bib_crop(arrival)
    if crop is None:
        raise HTTPException(404, "No bib image saved for this arrival")

    crop_path = _save_exemplar(race_id, arrival_id, arrival.bib, crop)
    if crop_path is None:
        raise HTTPException(500, "Could not save the bib crop – is the disk full?")

    # One exemplar per arrival, however often it is confirmed
    row = next(iter(_exemplars_of(db, [arrival_id])), None)
    if row is None:
        row = BibFeedback(race_id=race_id, arrival_id=arrival_id)
        db.add(row)
    elif row.crop_path != crop_path:
        delete_file(row.crop_path)
    row.bib = arrival.bib
    row.crop_path = crop_path
    row.feature_vector = _compute_feature(crop)

    gallery_conf = compute_gallery_confidence(
        crop, arrival.bib, race_id, db, exclude_arrival_id=arrival_id,
    )
    arrival.gallery_confidence = gallery_conf
    audit(db, race_id, "feedback", {"bib": arrival.bib, "gallery_confidence": gallery_conf}, arrival_id)
    db.commit()

    return {
        "arrival_id": arrival_id,
        "bib": arrival.bib,
        "gallery_confidence": gallery_conf,
        "crop_path": crop_path,
        "message": "Feedback accepted – gallery updated",
    }


@router.get("/feedback", summary="Retrieve gallery exemplars for this arrival's bib")
def get_feedback(
    race_id: str,
    arrival_id: str,
    db: Session = Depends(get_db),
):
    """Return the number of gallery exemplars stored for the bib on this arrival."""
    arrival = get_arrival_or_404(db, race_id, arrival_id)

    if not arrival.bib:
        return {"bib": None, "exemplar_count": 0, "gallery_confidence": None}

    count = (
        db.query(BibFeedback)
        .filter(BibFeedback.race_id == race_id, BibFeedback.bib == arrival.bib)
        .count()
    )
    return {
        "bib": arrival.bib,
        "exemplar_count": count,
        "gallery_confidence": arrival.gallery_confidence,
    }
