"""Turns finish events into saved arrivals, off the frame loop.

A rider is stored the moment their burst is complete, as "needs review" and without a
bib.  Pictures and the bib follow: reading a bib takes dozens of OCR calls, and neither
a slow or broken OCR engine nor a full disk may cost a rider or their time.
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
from app.core.evidence import save_burst, write_jpeg
from app.core.ocr import (
    BibViews, OcrResult, OcrUnavailableError, bib_views, get_ocr_engine, photo_views, read_bib,
)
from app.core.types import Candidate as FinishEvent, Frame
from app.models.ranking import next_auto_position, ranked_arrivals
from app.models.tables import Arrival, Race

logger = logging.getLogger(__name__)

# Decoded frames held by bursts that aren't on disk yet (a 1080p frame is 6 MB)
_MAX_PENDING_BYTES = 512 * 1024 ** 2
# Cut-out pictures waiting for OCR
_MAX_UNREAD_BYTES = 512 * 1024 ** 2
# What is left of a burst, or of a rider's cut-outs, when that is exceeded
_THINNED_FRAMES = 8
_SAVE_ATTEMPTS = 3
_SAVE_RETRY_S = 0.5

# An OCR engine that hangs is given up on after ...
_LOAD_TIMEOUT_S = 600.0  # ... this long; a first start may have to download its models
_LOAD_TIMEOUT_STOPPING_S = 10.0  # ... or this long once somebody pressed Stop
_STUCK_AFTER_S = 30.0  # ... this much more than one rider may take
_SKIP_GRACE_S = 2.0  # ... or this long when the caller can't wait
# When to mention that everybody is waiting for it to load
_LOAD_NOTICE_S = 15.0

# How serious a warning is: 0 = somebody may have to add a rider by hand
LOST, INCOMPLETE = 0, 2


@dataclass
class _Job:
    event: FinishEvent
    frames: list[Frame]
    row_id: str | None = None


@dataclass
class _Unread:
    event: FinishEvent
    row_id: str
    views: BibViews
    burst_dir: str | None


def _thin(event: FinishEvent, frames: list[Frame], keep: int) -> list[Frame]:
    """Evenly spaced subset of *frames* that still contains the crossing frame."""
    if len(frames) <= keep:
        return frames
    crossing = min(range(len(frames)), key=lambda i: abs(frames[i].index - event.frame_index))
    if keep <= 1:
        return [frames[crossing]]
    picked = {round(i * (len(frames) - 1) / (keep - 1)) for i in range(keep)}
    picked.add(crossing)
    return [frames[i] for i in sorted(picked)]


class ArrivalRecorder:
    """Two worker threads: one stores riders and their pictures, one reads bibs.

    Events are stored in the order they are submitted (crossing order), so the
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
        on_arrival: Callable[[dict[str, Any], bool], None],
        on_warning: Callable[..., None],
        stopping: threading.Event,
        skip_ocr: threading.Event,
    ):
        """*on_arrival(message, is_new)* is called for every new or changed row,
        *on_warning(text, key, rank)* for problems (text None = no longer true).
        *stopping*: somebody pressed Stop; *skip_ocr*: leave the remaining bibs unread.
        """
        self._race_id = race_id
        self._run_id = run_id
        self._session_factory = session_factory
        self._cfg = cfg
        self._reading_zone = reading_zone
        self._live = live
        self._on_arrival = on_arrival
        self._on_warning = on_warning
        self._stopping = stopping
        self._skip_ocr = skip_ocr

        self._row_ids: list[str] = []  # arrivals stored by this run
        self._changed = threading.Condition()  # guards everything below
        self._closed = False
        self._waiting: deque[_Job] = deque()  # not stored yet
        self._unsaved: deque[_Job] = deque()  # stored, pictures still in memory
        self._unread: deque[_Unread] = deque()  # the first one is being read
        self._no_more_to_read = False
        self._ocr_state = "loading"  # loading | ready | unavailable
        self._busy_since = time.monotonic()  # loading, or reading the current rider
        self._write_lock = threading.Lock()  # held while a reading is written
        self._abandoned = False
        self._saver = threading.Thread(target=self._save_all, name=f"recorder-{race_id}", daemon=True)
        self._reader = threading.Thread(target=self._read_all, name=f"ocr-{race_id}", daemon=True)

    # ── Called by the frame loop ───────────────────────────────────

    def start(self) -> None:
        self._busy_since = time.monotonic()
        self._saver.start()
        self._reader.start()

    def submit(self, event: FinishEvent, frames: list[Frame]) -> None:
        """Queue one finisher.  Over the memory limit a file waits and a live burst is thinned out."""
        with self._changed:
            if self._live:
                for keep in (_THINNED_FRAMES, 1):
                    if self._is_full(frames):
                        frames = _thin(event, frames, keep)
                if self._is_full(frames, factor=2):
                    frames = []
            else:
                self._changed.wait_for(lambda: not self._is_full(frames))
            self._waiting.append(_Job(event, frames))
            self._changed.notify_all()

    def finish(self) -> None:
        """Wait until every submitted finisher is stored, and read unless OCR hangs."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._saver.join()
        with self._changed:
            self._no_more_to_read = True
            self._changed.notify_all()
        self._wait_for_ocr()

    def _is_full(self, new_frames: list[Frame], factor: int = 1) -> bool:
        jobs = [*self._waiting, *self._unsaved]
        if not jobs:
            return False
        # Bursts of riders close together share most of their frames
        unique = {id(f): f for frames in (new_frames, *(j.frames for j in jobs)) for f in frames}
        return sum(f.image.nbytes for f in unique.values()) > factor * _MAX_PENDING_BYTES

    # ── First thread: rows and pictures ────────────────────────────

    def _save_all(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting or self._unsaved or self._closed)
                new = list(self._waiting)
                self._unsaved.extend(new)
                self._waiting.clear()
                if not self._unsaved:
                    return
            # Everybody's time first: writing the pictures of one rider takes a moment
            for job in new:
                self._store(job)
            job = self._unsaved[0]
            try:
                self._save_pictures(job)
            except Exception as e:
                logger.exception("Pictures of track %d failed", job.event.track_id)
                self._on_warning(f"Pictures could not be saved: {e}", "pictures", INCOMPLETE)
            with self._changed:
                self._unsaved.popleft()
                self._changed.notify_all()
            del job, new  # or their frames stay in memory until the next rider

    def _retry(self, what: str, action: Callable[[Session, bool], Any]) -> Any:
        """Run *action(db, is_last_attempt)* until it works; the last failure is raised."""
        for attempt in range(1, _SAVE_ATTEMPTS + 1):
            try:
                with self._session_factory() as db:
                    return action(db, attempt == _SAVE_ATTEMPTS)
            except Exception:
                if attempt == _SAVE_ATTEMPTS:
                    raise
                logger.exception("%s failed, retrying", what)
                time.sleep(_SAVE_RETRY_S)

    def _store(self, job: _Job) -> None:
        event, det = job.event, job.event.detection

        def insert(db: Session, last_attempt: bool) -> tuple[str, dict[str, Any]] | None:
            if db.get(Race, self._race_id) is None:
                logger.warning("Race %s was deleted; arrival dropped", self._race_id)
                return None
            fields: dict[str, Any] = {"status": "NEEDS_REVIEW"}
            if not last_attempt:  # perhaps one of the extras is what the database rejects
                fields.update(
                    bbox=None if det is None else [round(float(v), 1) for v in (det.x1, det.y1, det.x2, det.y2)],
                    confidence=0.0, candidates=[],
                )
            arrival = self._insert(db, event, fields)
            return arrival.id, self._describe(db, arrival)

        try:
            stored = self._retry(f"Saving the arrival of track {event.track_id}", insert)
        except Exception:
            logger.exception("Arrival lost  track=%d  ts=%.1f ms", event.track_id, event.timestamp_ms)
            self._on_warning(
                f"The arrival at {event.timestamp_ms / 1000:.3f} s could not be saved. Add it by hand.",
                f"lost-{event.track_id}", LOST,
            )
            return
        if stored is not None:
            job.row_id, message = stored
            self._row_ids.append(job.row_id)
            self._on_arrival(message, True)

    def _save_pictures(self, job: _Job) -> None:
        event, frames, burst_dir = job.event, job.frames, None
        try:
            crossing_path, burst_dir = save_burst(
                event, frames, self._cfg.output.base_dir, self._race_id, self._run_id,
            )
        except Exception as e:
            logger.exception("Could not save the burst of track %d", event.track_id)
            self._on_warning(f"Pictures could not be saved: {e}", "pictures", INCOMPLETE)
        if job.row_id is None:
            return
        if burst_dir:
            # Evidence, not an opinion: it belongs to the row whoever edited it meanwhile
            def add(db: Session, last_attempt: bool) -> dict[str, Any] | None:
                self._row(db, job.row_id).filter(Arrival.burst_dir.is_(None)).update(
                    {"crossing_frame_path": crossing_path or None, "burst_dir": burst_dir},
                    synchronize_session=False,
                )
                db.commit()
                arrival = db.get(Arrival, job.row_id)
                return self._describe(db, arrival) if arrival is not None else None

            try:
                message = self._retry(f"Linking the pictures of track {event.track_id}", add)
            except Exception as e:
                logger.exception("Pictures of track %d not linked", event.track_id)
                self._on_warning(f"Pictures could not be saved: {e}", "pictures", INCOMPLETE)
                message = None
            if message is not None:
                self._on_arrival(message, False)

        if self._ocr_state == "unavailable" or self._skip_ocr.is_set():
            return
        if event.detection is None:
            views = photo_views(frames)
        else:
            other_ids = tuple(i for i in (event.partner_id, *event.former_ids) if i is not None)
            views = bib_views(frames, event.detection, self._reading_zone, event.frame_index, other_ids)
        self._queue_for_reading(_Unread(event, job.row_id, views, burst_dir))

    def _queue_for_reading(self, item: _Unread) -> None:
        def full(factor: int = 1) -> bool:
            waiting = sum(u.views.nbytes for u in self._unread)
            return waiting > 0 and waiting + item.views.nbytes > factor * _MAX_UNREAD_BYTES

        with self._changed:
            # A file can wait for OCR as long as that gets anywhere
            while (
                full() and not self._live and self._ocr_state == "ready"
                and not self._is_stuck() and not self._skip_ocr.is_set()
            ):
                self._changed.wait(1.0)
            if full():
                item.views = item.views.thinned(_THINNED_FRAMES)
            if full(factor=2):
                self._on_warning(
                    "Reading bibs can't keep up: some riders were left without a bib", "unread", INCOMPLETE,
                )
                return
            self._unread.append(item)
            self._changed.notify_all()

    # ── Second thread: bibs ────────────────────────────────────────

    def _read_all(self) -> None:
        state = "unavailable"
        try:
            if not self._skip_ocr.is_set():
                get_ocr_engine(self._cfg.ocr.engine).ensure_ready()
                state = "ready"
        except OcrUnavailableError as e:
            self._on_warning(f"Riders are timed, but bibs can't be read: {e}", "ocr", INCOMPLETE)
        except Exception as e:
            logger.exception("OCR engine failed to start")
            self._on_warning(f"Riders are timed, but bibs can't be read: {e}", "ocr", INCOMPLETE)

        while True:
            with self._changed:
                self._ocr_state = state
                self._changed.notify_all()
                self._changed.wait_for(lambda: self._unread or self._no_more_to_read or self._abandoned)
                if not self._unread or self._abandoned:
                    return
                item = self._unread[0]
                self._busy_since = time.monotonic()
            if state == "ready" and not self._skip_ocr.is_set():
                self._read(item)
            with self._changed:
                self._unread.popleft()

    def _is_stuck(self) -> bool:
        busy = time.monotonic() - self._busy_since
        return bool(self._unread) and busy > self._cfg.ocr.max_seconds_per_rider + _STUCK_AFTER_S

    def _wait_for_ocr(self) -> None:
        started = time.monotonic()
        skipped_at = stopped_at = None
        while self._unread and self._reader.is_alive():
            self._reader.join(0.02)
            now = time.monotonic()
            if self._skip_ocr.is_set():
                skipped_at = skipped_at or now
                if now - skipped_at > _SKIP_GRACE_S:
                    self._abandon(None)
            elif self._ocr_state == "loading":
                if self._stopping.is_set():
                    stopped_at = stopped_at or now
                loading = now - self._busy_since
                if loading > _LOAD_TIMEOUT_S or (stopped_at and now - stopped_at > _LOAD_TIMEOUT_STOPPING_S):
                    self._abandon(f"the OCR engine was still loading after {loading:.0f} s")
                elif now - started > _LOAD_NOTICE_S:
                    self._on_warning(
                        "Every rider is timed. The OCR engine is still loading to read their bibs; "
                        "press Stop to go on without.", "loading", INCOMPLETE,
                    )
            elif self._is_stuck():
                self._abandon("the OCR engine stopped responding")
            if self._abandoned:
                break
        self._on_warning(None, "loading", INCOMPLETE)

    def _abandon(self, reason: str | None) -> None:
        """Leave the OCR thread behind: a call into a hanging library can't be cancelled."""
        with self._write_lock:
            self._abandoned = True
        if reason:
            self._on_warning(
                f"{len(self._unread)} riders are timed but were left without a bib: {reason}",
                "abandoned", INCOMPLETE,
            )
        with self._changed:
            self._changed.notify_all()

    def _read(self, item: _Unread) -> None:
        event = item.event
        try:
            ocr = read_bib(
                item.views, self._cfg.ocr, lambda: self._skip_ocr.is_set() or self._abandoned,
            )
            if ocr.error:
                self._on_warning(f"Bib reading failed: {ocr.error}", "reading", INCOMPLETE)
        except Exception as e:
            logger.exception("OCR failed for track %d", event.track_id)
            self._on_warning(f"Bib reading failed: {e}", "reading", INCOMPLETE)
            return

        crop_path = None
        if ocr.crop is not None and item.burst_dir and not self._abandoned:
            try:
                crop_path = os.path.join(item.burst_dir, "bib_crop.jpg")
                write_jpeg(crop_path, ocr.crop)
            except Exception:
                logger.exception("Could not save the bib crop of track %d", event.track_id)
                crop_path = None

        with self._write_lock:
            if self._abandoned:
                return
            try:
                messages = self._retry(
                    f"Saving the bib of track {event.track_id}",
                    lambda db, last: self._store_bib(db, item, ocr, crop_path, minimal=last),
                )
            except Exception:
                logger.exception("Bib lost  track=%d  bib=%s", event.track_id, ocr.bib)
                self._on_warning(
                    f"The bib of the rider at {event.timestamp_ms / 1000:.3f} s could not be saved",
                    f"bib-{event.track_id}", INCOMPLETE,
                )
                return
        for message in messages:
            self._on_arrival(message, False)

    def _store_bib(
        self, db: Session, item: _Unread, ocr: OcrResult, crop_path: str | None, minimal: bool,
    ) -> list[dict[str, Any]]:
        """Complete a stored row; returns the messages for all rows that changed.

        A row that a person has edited, merged or deleted since it was stored is left alone.
        """
        trusted = (
            not minimal
            and ocr.bib is not None and ocr.corroborated and not ocr.ambiguous
            and ocr.confidence >= self._cfg.ocr.confidence_threshold
            # Nobody saw this rider cross: a person has to look at the time as well
            and item.event.observed
            # A single uploaded photo can't confirm its own number
            and item.event.detection is not None
        )
        fields: dict[str, Any] = {"bib": ocr.bib, "confidence": ocr.confidence}
        if not minimal:
            fields["candidates"] = ocr.candidates
            if ocr.bib and ocr.crop is not None:
                fields["gallery_confidence"] = self._gallery_confidence(ocr, db)

        changed = [item.row_id]
        if ocr.bib is not None:
            # The same number twice: at least one of them is wrong, and nothing tells which
            twins = [twin for (twin,) in db.query(Arrival.id).filter(
                Arrival.id.in_(self._row_ids), Arrival.id != item.row_id,
                Arrival.bib == ocr.bib, Arrival.status != "MERGED",
            )]
            trusted = trusted and not twins
            for twin in twins:
                changed += [twin] * self._row(db, twin, untouched=True).filter(
                    Arrival.status == "AUTO_OK",
                ).update({"status": "NEEDS_REVIEW"}, synchronize_session=False)
        fields["status"] = "AUTO_OK" if trusted else "NEEDS_REVIEW"

        # In the WHERE clause, because a person may edit the row at this very moment
        self._row(db, item.row_id, untouched=True).filter(
            Arrival.status == "NEEDS_REVIEW",
        ).update(fields, synchronize_session=False)
        if crop_path:
            self._row(db, item.row_id).filter(Arrival.bib_crop_path.is_(None)).update(
                {"bib_crop_path": crop_path}, synchronize_session=False,
            )
        db.commit()
        logger.info("Bib read  id=%s  bib=%s  status=%s", item.row_id, ocr.bib, fields["status"])
        rows = [db.get(Arrival, row_id, populate_existing=True) for row_id in changed]
        return [self._describe(db, a) for a in rows if a is not None and a.status != "MERGED"]

    # ── Database ───────────────────────────────────────────────────

    @staticmethod
    def _row(db: Session, row_id: str, untouched: bool = False):
        query = db.query(Arrival).filter(Arrival.id == row_id)
        return query.filter(Arrival.edited.is_(False)) if untouched else query

    def _describe(self, db: Session, arrival: Arrival) -> dict[str, Any]:
        try:
            return self._message(db, arrival)
        except Exception:
            logger.exception("Could not describe arrival %s", arrival.id)
            return {}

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
            "Arrival persisted  id=%s  track=%d  ts=%.1f ms  pos=%d",
            arrival.id, event.track_id, event.timestamp_ms, position,
        )
        return arrival

    def _message(self, db: Session, arrival: Arrival) -> dict[str, Any]:
        """WebSocket message for a new or changed row: as the API returns it, plus the older flat keys."""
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
