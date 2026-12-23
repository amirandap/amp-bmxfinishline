"""Turns finish events into saved arrivals, off the frame loop.

Reading a bib takes dozens of OCR calls.  Done in the frame loop, a live stream
falls seconds behind for every rider, so one worker thread does it instead.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.config import AppConfig
from app.core.burst import save_burst, write_jpeg
from app.core.crossing import FinishEvent
from app.core.ingest import Frame
from app.core.ocr import OcrResult, OcrUnavailableError, extract_bib, get_ocr_engine
from app.models.ranking import next_auto_position, ranked_arrivals
from app.models.tables import Arrival, Race

logger = logging.getLogger(__name__)

# Decoded frames held by waiting bursts (a 1080p frame is 6 MB)
_MAX_PENDING_BYTES = 1024 ** 3
# What is left of a live burst when that is exceeded
_THINNED_FRAMES = 8
_SAVE_ATTEMPTS = 3
_SAVE_RETRY_S = 0.5


@dataclass
class _Job:
    event: FinishEvent
    frames: list[Frame]


def _thin(event: FinishEvent, frames: list[Frame], keep: int) -> list[Frame]:
    """Evenly spaced subset of *frames* that still contains the crossing frame."""
    if len(frames) <= keep:
        return frames
    picked = {round(i * (len(frames) - 1) / (keep - 1)) for i in range(keep)}
    picked.add(min(range(len(frames)), key=lambda i: abs(frames[i].index - event.frame_index)))
    return [frames[i] for i in sorted(picked)]


class ArrivalRecorder:
    """Single worker thread: save burst → read bib → store the arrival.

    Events are handled in the order they are submitted (crossing order), so the
    order of the rows never depends on how long OCR takes.  Whatever goes wrong
    for one rider, the arrival itself is stored.
    """

    def __init__(
        self,
        race_id: str,
        run_id: str,
        session_factory: Callable[[], Session],
        cfg: AppConfig,
        reading_zone: list[list[float]] | None,
        live: bool,
        on_arrival: Callable[[dict[str, Any]], None],
        on_warning: Callable[[str], None],
        skip_ocr: threading.Event,
    ):
        self._race_id = race_id
        self._run_id = run_id
        self._session_factory = session_factory
        self._cfg = cfg
        self._reading_zone = reading_zone
        self._live = live
        self._on_arrival = on_arrival
        self._on_warning = on_warning
        self._skip_ocr = skip_ocr

        self._row_ids: list[str] = []  # arrivals stored by this run
        self._ocr_ready = False
        self._closed = False
        self._waiting: deque[_Job] = deque()
        self._current: _Job | None = None
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name=f"recorder-{race_id}", daemon=True)

    # ── Called by the frame loop ───────────────────────────────────

    def start(self) -> None:
        self._thread.start()

    def submit(self, event: FinishEvent, frames: list[Frame]) -> None:
        """Queue one finisher.  Over the memory limit a file waits and a live burst is thinned out."""
        with self._changed:
            if self._live:
                if self._is_full(frames):
                    frames = _thin(event, frames, _THINNED_FRAMES)
            else:
                self._changed.wait_for(lambda: not self._is_full(frames))
            self._waiting.append(_Job(event, frames))
            self._changed.notify_all()

    def finish(self) -> None:
        """Wait until every submitted finisher is stored."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._thread.join()

    def _is_full(self, new_frames: list[Frame]) -> bool:
        jobs = [*self._waiting, *([self._current] if self._current else [])]
        if not jobs:
            return False
        # Bursts of riders close together share most of their frames
        unique = {id(f): f for frames in (new_frames, *(j.frames for j in jobs)) for f in frames}
        return sum(f.image.nbytes for f in unique.values()) > _MAX_PENDING_BYTES

    # ── Worker thread ──────────────────────────────────────────────

    def _run(self) -> None:
        self._prepare_ocr()
        while True:
            with self._changed:
                self._current = None
                self._changed.notify_all()
                self._changed.wait_for(lambda: self._waiting or self._closed)
                if not self._waiting:
                    return
                self._current = self._waiting.popleft()
            try:
                self._record(self._current)
            except Exception:
                event = self._current.event
                logger.exception("Arrival lost  track=%d  ts=%.1f ms", event.track_id, event.timestamp_ms)
                self._on_warning(
                    f"The arrival at {event.timestamp_ms / 1000:.3f} s could not be saved. Add it by hand."
                )

    def _prepare_ocr(self) -> None:
        if self._skip_ocr.is_set():
            return
        try:
            get_ocr_engine(self._cfg.ocr.engine).ensure_ready()
            self._ocr_ready = True
        except OcrUnavailableError as e:
            self._on_warning(f"Riders are timed, but bibs can't be read: {e}")
        except Exception as e:
            logger.exception("OCR engine failed to start")
            self._on_warning(f"Riders are timed, but bibs can't be read: {e}")

    def _record(self, job: _Job) -> None:
        event, frames = job.event, job.frames
        det = event.detection
        fields: dict[str, Any] = {
            "bbox": [round(float(v), 1) for v in (det.x1, det.y1, det.x2, det.y2)],
            "confidence": 0.0,
            "candidates": [],
        }

        try:
            fields["crossing_frame_path"], fields["burst_dir"] = save_burst(
                event, frames, self._cfg.output.base_dir, self._race_id, self._run_id,
            )
        except Exception as e:
            logger.exception("Could not save the burst of track %d", event.track_id)
            self._on_warning(f"Pictures could not be saved: {e}")

        ocr = OcrResult(bib=None, confidence=0.0, candidates=[])
        if self._ocr_ready and not self._skip_ocr.is_set():
            try:
                ocr = extract_bib(
                    frames, det, self._cfg.ocr, self._reading_zone,
                    crossing_frame_index=event.frame_index,
                    partner_id=event.partner_id,
                    should_stop=self._skip_ocr.is_set,
                )
                if ocr.error:
                    self._on_warning(f"Bib reading failed: {ocr.error}")
            except Exception as e:
                logger.exception("OCR failed for track %d", event.track_id)
                self._on_warning(f"Bib reading failed: {e}")
        fields.update(bib=ocr.bib, confidence=ocr.confidence, candidates=ocr.candidates)

        if ocr.crop is not None and fields.get("burst_dir"):
            try:
                path = os.path.join(fields["burst_dir"], "bib_crop.jpg")
                write_jpeg(path, ocr.crop)
                fields["bib_crop_path"] = path
            except Exception:
                logger.exception("Could not save the bib crop of track %d", event.track_id)

        trusted = (
            ocr.bib is not None and ocr.corroborated and not ocr.ambiguous
            and ocr.confidence >= self._cfg.ocr.confidence_threshold
        )
        fields["status"] = "AUTO_OK" if trusted else "NEEDS_REVIEW"
        self._store(event, fields, ocr)

    def _store(self, event: FinishEvent, fields: dict[str, Any], ocr: OcrResult) -> None:
        for attempt in range(1, _SAVE_ATTEMPTS + 1):
            if attempt == _SAVE_ATTEMPTS:
                # Perhaps one of the extras is what the database rejects
                fields = {"status": "NEEDS_REVIEW"}
            with self._session_factory() as db:
                if db.get(Race, self._race_id) is None:
                    logger.warning("Race %s was deleted; arrival dropped", self._race_id)
                    return
                if fields.get("bib") and ocr.crop is not None:
                    fields["gallery_confidence"] = self._gallery_confidence(ocr, db)
                try:
                    arrival = self._insert(db, event, fields)
                except Exception:
                    db.rollback()
                    if attempt == _SAVE_ATTEMPTS:
                        raise
                    logger.exception("Saving the arrival of track %d failed, retrying", event.track_id)
                    time.sleep(_SAVE_RETRY_S)
                    continue
                self._row_ids.append(arrival.id)
                try:
                    message = self._message(db, arrival)
                except Exception:
                    logger.exception("Could not describe arrival %s", arrival.id)
                    message = {}
            self._on_arrival(message)
            return

    def _gallery_confidence(self, ocr: OcrResult, db: Session) -> float | None:
        from app.api.feedback import compute_gallery_confidence
        try:
            return compute_gallery_confidence(ocr.crop, ocr.bib, self._race_id, db)
        except Exception:
            logger.exception("Gallery matching failed for bib %s", ocr.bib)
            db.rollback()
            return None

    def _insert(self, db: Session, event: FinishEvent, fields: dict[str, Any]) -> Arrival:
        position = next_auto_position(db, self._race_id)
        # A rider hidden while crossing is noticed frames later, with a crossing time
        # before that of riders already stored: move those back.  Only this run's rows
        # count, because timestamps restart with every clip.
        overtaken = (
            db.query(Arrival.auto_position)
            .filter(
                Arrival.id.in_(self._row_ids),
                Arrival.timestamp_ms > event.timestamp_ms,
                Arrival.auto_position.is_not(None),
            )
            .order_by(Arrival.auto_position)
            .first()
        )
        if overtaken is not None:
            position = overtaken[0]
            db.query(Arrival).filter(
                Arrival.race_id == self._race_id, Arrival.auto_position >= position,
            ).update({Arrival.auto_position: Arrival.auto_position + 1}, synchronize_session=False)

        arrival = Arrival(
            race_id=self._race_id,
            track_id=event.track_id,
            timestamp_ms=event.timestamp_ms,
            auto_position=position,
            **fields,
        )
        db.add(arrival)
        db.commit()
        logger.info(
            "Arrival persisted  id=%s  bib=%s  pos=%d  status=%s",
            arrival.id, arrival.bib, position, arrival.status,
        )
        return arrival

    def _message(self, db: Session, arrival: Arrival) -> dict[str, Any]:
        """WebSocket message: the arrival as the API returns it, plus the older flat keys."""
        from app.schemas import ArrivalOut

        position = 1 + [a.id for a in ranked_arrivals(db, self._race_id)].index(arrival.id)
        columns = {
            name: getattr(arrival, name) for name in ArrivalOut.model_fields if hasattr(arrival, name)
        }
        out = ArrivalOut(**{
            **columns,
            "effective_position": position,
            "has_image": bool(arrival.crossing_frame_path),
            "has_crop": bool(arrival.bib_crop_path),
        }).model_dump(mode="json")
        return {
            "type": "arrival",
            "arrival": out,
            "position": position,
            **{key: out[key] for key in ("id", "bib", "confidence", "timestamp_ms", "status")},
        }
