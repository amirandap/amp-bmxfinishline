"""Arrivals CRUD + manual correction endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.common import audit, get_arrival_or_404, get_race_or_404, is_file
from app.api.feedback import drop_feedback, follow_bib_change
from app.models import get_db
from app.models.ranking import pin_order, rank_arrivals, ranked_arrivals
from app.models.tables import Arrival
from app.schemas import (
    ArrivalCreate,
    ArrivalOut,
    ArrivalPatch,
    BurstOut,
    MergeIn,
    ReorderIn,
)

router = APIRouter(prefix="/races/{race_id}/arrivals", tags=["arrivals"])


def _to_out(a: Arrival, position: int | None) -> ArrivalOut:
    return ArrivalOut(
        id=a.id,
        race_id=a.race_id,
        track_id=a.track_id,
        timestamp_ms=a.timestamp_ms,
        bib=a.bib,
        confidence=a.confidence or 0.0,
        candidates=a.candidates,
        status=a.status or "NEEDS_REVIEW",
        auto_position=a.auto_position,
        manual_position=a.manual_position,
        crossing_frame_path=a.crossing_frame_path,
        burst_dir=a.burst_dir,
        merged_into=a.merged_into,
        edited=a.edited,
        effective_position=position,
        gallery_confidence=a.gallery_confidence,
        bbox=a.bbox,
        has_image=is_file(a.crossing_frame_path),
        has_crop=is_file(a.bib_crop_path),
    )


def _list_out(db: Session, race_id: str) -> list[ArrivalOut]:
    return [_to_out(a, i) for i, a in enumerate(ranked_arrivals(db, race_id), start=1)]


def _one_out(db: Session, arrival: Arrival) -> ArrivalOut:
    ranked = ranked_arrivals(db, arrival.race_id)
    position = next((i for i, a in enumerate(ranked, start=1) if a.id == arrival.id), None)
    return _to_out(arrival, position)


# ── List / create arrivals ─────────────────────────────────────────

@router.get("", response_model=list[ArrivalOut])
def list_arrivals(race_id: str, db: Session = Depends(get_db)):
    get_race_or_404(db, race_id)
    return _list_out(db, race_id)


@router.post("", response_model=ArrivalOut, status_code=201)
def create_arrival(race_id: str, body: ArrivalCreate, db: Session = Depends(get_db)):
    """Add a rider the camera missed.  Its timestamp decides where it ranks."""
    get_race_or_404(db, race_id)
    arrival = Arrival(
        race_id=race_id,
        timestamp_ms=body.timestamp_ms,
        bib=body.bib or None,
        # A bib typed in by a person is certain
        confidence=1.0 if body.bib else 0.0,
        status=body.status,
        edited=True,
    )
    db.add(arrival)
    db.flush()  # assigns the id
    audit(db, race_id, "create_arrival", body.model_dump(), arrival.id)
    db.commit()
    return _one_out(db, arrival)


# ── Delete arrival ─────────────────────────────────────────────────

@router.delete("/{arrival_id}", status_code=204)
def delete_arrival(race_id: str, arrival_id: str, db: Session = Depends(get_db)):
    """Hard-delete an arrival record."""
    arrival = get_arrival_or_404(db, race_id, arrival_id)
    audit(db, race_id, "delete_arrival", {
        "bib": arrival.bib,
        "timestamp_ms": arrival.timestamp_ms,
        "position": _one_out(db, arrival).effective_position,
    }, arrival_id)
    drop_feedback(db, [arrival_id])
    db.delete(arrival)
    db.commit()


# ── Serve evidence images ──────────────────────────────────────────

@router.get("/{arrival_id}/image", response_class=FileResponse)
def get_arrival_image(race_id: str, arrival_id: str, db: Session = Depends(get_db)):
    """Return the crossing-frame JPEG for a given arrival."""
    arrival = get_arrival_or_404(db, race_id, arrival_id)
    if not is_file(arrival.crossing_frame_path):
        raise HTTPException(404, "Image not available")
    return FileResponse(arrival.crossing_frame_path, media_type="image/jpeg")


@router.get("/{arrival_id}/crop", response_class=FileResponse)
def get_arrival_crop(race_id: str, arrival_id: str, db: Session = Depends(get_db)):
    """Return the JPEG crop the bib was read from."""
    arrival = get_arrival_or_404(db, race_id, arrival_id)
    if not is_file(arrival.bib_crop_path):
        raise HTTPException(404, "Bib crop not available")
    return FileResponse(arrival.bib_crop_path, media_type="image/jpeg")


def _burst_files(arrival: Arrival) -> list[Path]:
    if not arrival.burst_dir:
        return []
    # File names start with a zero-padded frame number, so this is time order
    return sorted(Path(arrival.burst_dir).glob("frame_*.jpg"))


@router.get("/{arrival_id}/burst", response_model=BurstOut)
def list_burst(race_id: str, arrival_id: str, db: Session = Depends(get_db)):
    """URLs of the frames around the crossing, in time order."""
    arrival = get_arrival_or_404(db, race_id, arrival_id)
    base = f"/races/{race_id}/arrivals/{arrival_id}/burst"
    return BurstOut(frames=[f"{base}/{n}" for n in range(len(_burst_files(arrival)))])


@router.get("/{arrival_id}/burst/{n}", response_class=FileResponse)
def get_burst_frame(race_id: str, arrival_id: str, n: int, db: Session = Depends(get_db)):
    files = _burst_files(get_arrival_or_404(db, race_id, arrival_id))
    if not 0 <= n < len(files):
        raise HTTPException(404, "Burst frame not available")
    return FileResponse(files[n], media_type="image/jpeg")


# ── Patch arrival (edit bib / status) ──────────────────────────────

@router.patch("/{arrival_id}", response_model=ArrivalOut)
def patch_arrival(race_id: str, arrival_id: str, body: ArrivalPatch, db: Session = Depends(get_db)):
    arrival = get_arrival_or_404(db, race_id, arrival_id)

    changes: dict = {}
    if body.bib is not None:
        changes["bib_old"] = arrival.bib
        _set_bib(db, arrival, body.bib or None)
        changes["bib_new"] = arrival.bib
    if body.status is not None:
        changes["status_old"] = arrival.status
        arrival.status = body.status
        arrival.merged_into = None  # giving a merged row a status brings it back
        changes["status_new"] = body.status

    if changes:
        arrival.edited = True
        audit(db, race_id, "patch_arrival", changes, arrival_id)
    db.commit()
    return _one_out(db, arrival)


def _set_bib(db: Session, arrival: Arrival, bib: str | None) -> None:
    if bib != arrival.bib:
        arrival.bib = bib
        follow_bib_change(db, arrival)


# ── Reorder ────────────────────────────────────────────────────────

@router.post("/reorder", response_model=list[ArrivalOut])
def reorder_arrivals(race_id: str, body: ReorderIn, db: Session = Depends(get_db)):
    """Put the listed arrivals first, in that order; the others follow as they were."""
    get_race_or_404(db, race_id)
    current = ranked_arrivals(db, race_id)
    by_id = {a.id: a for a in current}
    for aid in body.arrival_ids_in_order:
        if aid not in by_id:
            raise HTTPException(404, f"Arrival {aid} not found in race (or merged into another)")

    listed = set(body.arrival_ids_in_order)
    # Every row gets a position: one without would compete with the listed ones
    pin_order(
        [by_id[aid] for aid in body.arrival_ids_in_order]
        + [a for a in current if a.id not in listed]
    )
    audit(db, race_id, "reorder", {
        "order": body.arrival_ids_in_order,
        "previous_order": [a.id for a in current],
    })
    db.commit()
    return _list_out(db, race_id)


# ── Merge ──────────────────────────────────────────────────────────

@router.post("/merge", response_model=ArrivalOut)
def merge_arrivals(race_id: str, body: MergeIn, db: Session = Depends(get_db)):
    """Fold one arrival into another that is the same rider."""
    if body.keep_id == body.merge_id:
        raise HTTPException(400, "Can't merge an arrival into itself")
    keep = get_arrival_or_404(db, race_id, body.keep_id, "keep arrival not found")
    merge = get_arrival_or_404(db, race_id, body.merge_id, "merge arrival not found")
    for arrival in (keep, merge):
        if arrival.status == "MERGED":
            raise HTTPException(409, f"Arrival {arrival.id} was already merged into {arrival.merged_into}")

    before = ranked_arrivals(db, race_id)
    better_index = min(before.index(keep), before.index(merge))

    keep.timestamp_ms = min(keep.timestamp_ms, merge.timestamp_ms)
    if keep.auto_position is None or merge.auto_position is None:
        keep.auto_position = keep.auto_position or merge.auto_position
    else:
        keep.auto_position = min(keep.auto_position, merge.auto_position)

    # A row typed in by hand has no evidence; don't lose what the camera saved
    if not keep.crossing_frame_path:
        keep.crossing_frame_path = merge.crossing_frame_path
        keep.burst_dir = merge.burst_dir
        keep.bbox = merge.bbox
    if not keep.bib_crop_path:
        keep.bib_crop_path = merge.bib_crop_path

    old_bib = keep.bib
    bib = (body.bib or None) if body.bib is not None else keep.bib or merge.bib
    if body.bib is None and not old_bib and merge.bib:
        keep.confidence = merge.confidence
        keep.candidates = merge.candidates
    _set_bib(db, keep, bib)
    keep.status = "MANUAL_OK"
    keep.edited = True

    # Rows that were merged into this one earlier now belong to the kept row
    db.query(Arrival).filter(
        Arrival.race_id == race_id, Arrival.merged_into == merge.id,
    ).update({"merged_into": keep.id}, synchronize_session="fetch")
    merge.status = "MERGED"
    merge.merged_into = keep.id

    # Same rider, so what was confirmed about the merged row is about this bib
    if merge.bib != keep.bib:
        drop_feedback(db, [merge.id])

    # The kept row takes the better of the two places.  Its position columns often
    # give that already; only pin the order when they don't.
    rest = [a for a in before if a not in (keep, merge)]
    wanted = rest[:better_index] + [keep] + rest[better_index:]
    if rank_arrivals(wanted) != wanted:
        pin_order(wanted)

    audit(db, race_id, "merge", {
        "merged_id": merge.id, "bib": keep.bib, "bib_old": old_bib, "merged_bib": merge.bib,
    }, keep.id)
    db.commit()
    return _one_out(db, keep)
