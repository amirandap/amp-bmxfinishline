"""End-to-end processing pipeline – orchestrates ingest → detect → cross → burst → OCR → persist."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.config import get_config, AppConfig
# Heavy ML imports are done lazily inside _process() to avoid hard dependency at import time
from app.models.tables import Race

logger = logging.getLogger(__name__)

_STATUS_INTERVAL_S = 1.0
_ACTIVE_STATES = ("running", "stopping")


@dataclass
class PipelineStatus:
    state: str = "idle"  # idle | running | stopping | finished | error
    frames_processed: int = 0
    total_frames: int | None = None  # None for live streams
    arrivals_detected: int = 0
    # Why the run failed, or (in any other state) a problem that didn't stop it
    error: str | None = None
    camera_moved: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Camera movement detector ───────────────────────────────────────

class _CameraMovementDetector:
    """Detects a shifted camera by registering sampled frames against a reference frame."""

    _WIDTH = 640  # working resolution

    def __init__(self, check_interval: int, displacement_threshold: float):
        self._interval = max(1, check_interval)
        self._threshold = displacement_threshold
        self._reference: np.ndarray | None = None
        self._window: np.ndarray | None = None
        # Pixel indices of the reference's strongest edges, one entry per part of the picture
        self._edge_tiles: list[tuple[np.ndarray, np.ndarray]] = []

    def check(self, frame_index: int, image: np.ndarray) -> bool:
        """Return True if significant camera movement is detected on this frame."""
        if frame_index % self._interval != 0:
            return False
        import cv2

        h, w = image.shape[:2]
        scale = min(1.0, self._WIDTH / w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        # Exposure changes with every cloud; only the structure of the picture matters
        gray = (gray - gray.mean()) / (gray.std() + 1e-6)

        if self._reference is None or self._reference.shape != gray.shape:
            self._window = cv2.createHanningWindow(size, cv2.CV_32F)
            self._set_reference(gray)
            return False

        (dx, dy), _ = cv2.phaseCorrelate(self._reference, gray, self._window)
        displacement = float(np.hypot(dx, dy)) / scale
        if displacement <= self._threshold:
            return False

        # A big rider close to the camera can win the correlation.  If the camera
        # moved, undoing the shift makes edges line up again all over the picture.
        undo = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned = cv2.warpAffine(gray, undo, size, borderMode=cv2.BORDER_REPLICATE)
        before, after = np.abs(gray - self._reference), np.abs(aligned - self._reference)
        lined_up = [np.median(after[tile]) < 0.7 * np.median(before[tile]) for tile in self._edge_tiles]
        if not lined_up or np.mean(lined_up) < 0.8:
            return False

        logger.warning(
            "Camera movement detected at frame %d (%.1f px > threshold %.1f px)",
            frame_index, displacement, self._threshold,
        )
        self._set_reference(gray)
        return True

    def _set_reference(self, gray: np.ndarray) -> None:
        import cv2
        self._reference = gray
        strength = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        typical = np.percentile(strength, 90)
        self._edge_tiles = []
        h, w = gray.shape
        for y in range(4):
            for x in range(6):
                top, left = y * h // 4, x * w // 6
                tile = strength[top:(y + 1) * h // 4, left:(x + 1) * w // 6]
                limit = np.percentile(tile, 90)
                if limit > 0.2 * typical:  # not in plain sky or tarmac, where any shift looks right
                    rows, cols = np.nonzero(tile >= limit)
                    self._edge_tiles.append((rows + top, cols + left))


class ProcessingPipeline:
    """Runs video processing for a single race in a background thread."""

    def __init__(self, race_id: str, session_factory):
        self._race_id = race_id
        self._session_factory = session_factory
        self._cfg: AppConfig = get_config()
        self._status = PipelineStatus()
        self._lock = threading.Lock()  # guards state changes, _thread and _source
        self._stop_flag = threading.Event()
        self._skip_ocr = threading.Event()
        self._thread: threading.Thread | None = None
        self._source = None
        self._last_publish = 0.0

    @property
    def status(self) -> PipelineStatus:
        return self._status

    @property
    def is_active(self) -> bool:
        """True from start() until every arrival is stored and the thread is done."""
        return (
            self._status.state in _ACTIVE_STATES
            and self._thread is not None
            and self._thread.is_alive()
        )

    def start(self, input_type: str, input_path: str, options: dict | None = None) -> None:
        with self._lock:
            if self.is_active:
                raise RuntimeError(_busy_message(self))
            self._stop_flag.clear()
            self._skip_ocr.clear()
            self._status = PipelineStatus(state="running")
            self._thread = threading.Thread(
                target=self._run,
                args=(input_type, input_path, options or {}),
                name=f"pipeline-{self._race_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, skip_ocr: bool = False) -> None:
        """Ask the run to end; riders that already crossed are still stored.

        *skip_ocr* stores them without reading their bibs, for when the caller
        can't wait (shutdown, deleting the race).
        """
        with self._lock:
            if not self.is_active:
                return
            if skip_ocr:
                self._skip_ocr.set()
            changed = self._status.state == "running"
            self._status.state = "stopping"
            self._stop_flag.set()
            if self._source is not None:
                self._source.interrupt()
        if changed:
            self._publish_status()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the run to end; True when it has."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    # ── Messages to the browser ────────────────────────────────────

    def _broadcast(self, message: dict[str, Any]) -> None:
        try:
            from app.api.ws import manager
            manager.broadcast_sync(self._race_id, message)
        except Exception:
            logger.exception("WebSocket broadcast failed")

    def _publish_status(self) -> None:
        self._last_publish = time.monotonic()
        self._broadcast({"type": "status", **self._status.as_dict()})

    def _warn(self, message: str) -> None:
        """Tell the user about a problem that doesn't stop the run (first one only)."""
        logger.warning("%s", message)
        if self._status.error is None:
            self._status.error = message
            self._publish_status()

    def _on_arrival(self, message: dict[str, Any]) -> None:
        self._status.arrivals_detected += 1
        if message:
            self._broadcast(message)

    # ── Main loop ──────────────────────────────────────────────────

    def _run(self, input_type: str, input_path: str, options: dict) -> None:
        error: str | None = None
        try:
            self._process(input_type, input_path, options)
        except ImportError as e:
            logger.exception("Missing dependency")
            error = (
                f"A required package is missing or broken ({e}). "
                "Install the dependencies with: pip install -r requirements.txt"
            )
        except Exception as e:
            logger.exception("Pipeline error")
            error = str(e) or type(e).__name__

        with self._lock:
            self._source = None
            if error is not None:
                self._status.error = error
            self._status.state = "finished" if error is None else "error"
        logger.info(
            "Pipeline %s  frames=%d  arrivals=%d",
            self._status.state, self._status.frames_processed, self._status.arrivals_detected,
        )
        self._publish_status()
        if error is not None:
            self._broadcast({"type": "error", "message": error})

    def _process(self, input_type: str, input_path: str, options: dict) -> None:
        # Lazy imports – keeps API startable without ML deps installed
        from app.core.ingest import create_source
        from app.core.detection import Detector
        from app.core.crossing import CrossingDetector
        from app.core.burst import BurstBuffer
        from app.core.recorder import ArrivalRecorder

        cfg = self._cfg
        with self._session_factory() as db:
            race: Race | None = db.get(Race, self._race_id)
            if race is None:
                raise RuntimeError(f"Race {self._race_id} not found")
            if not race.finish_line or not race.roi_polygon:
                raise RuntimeError("Calibration (roi_polygon & finish_line) must be set before processing")
            roi_polygon: list[list[float]] = race.roi_polygon
            finish_line: list[list[float]] = race.finish_line
            reading_zone: list[list[float]] | None = race.reading_zone

        stream_args: dict[str, Any] = {}
        if input_type != "file":
            stream_args = {k: options[k] for k in ("width", "height", "fps") if options.get(k)}
            stream_args["defaults"] = cfg.rtmp

        source = create_source(input_type, input_path, **stream_args)
        detector = recorder = None
        try:
            with self._lock:
                self._source = source
                if self._stop_flag.is_set():
                    source.interrupt()
            self._status.total_frames = source.total_frames
            self._publish_status()

            detector = Detector(cfg)
            crossing_det = CrossingDetector(
                finish_line,
                cooldown_seconds=cfg.crossing.cooldown_seconds,
                crossing_direction=cfg.crossing.crossing_direction,
                crossing_point=cfg.crossing.crossing_point,
                interpolate_timestamp=cfg.crossing.interpolate_timestamp,
                dedup_overlap=cfg.crossing.dedup_overlap,
                line_margin=cfg.crossing.line_margin,
            )
            burst_buf = BurstBuffer(cfg.burst.frames_before, cfg.burst.frames_after)
            cam_movement = _CameraMovementDetector(
                cfg.camera.check_interval, cfg.camera.displacement_threshold,
            )
            recorder = ArrivalRecorder(
                race_id=self._race_id,
                run_id=f"run_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:4]}",
                session_factory=self._session_factory,
                cfg=cfg,
                reading_zone=reading_zone,
                live=source.is_live,
                on_arrival=self._on_arrival,
                on_warning=self._warn,
                skip_ocr=self._skip_ocr,
            )
            recorder.start()

            try:
                for frame in source.frames():
                    if self._stop_flag.is_set():
                        logger.info("Pipeline stop requested")
                        break
                    self._status.frames_processed = frame.index + 1

                    if cam_movement.check(frame.index, frame.image) and not self._status.camera_moved:
                        self._status.camera_moved = True
                        self._publish_status()

                    frame.detections = detector.detect_and_track(frame.image, roi_polygon)
                    for ev in crossing_det.update(frame.detections, frame.timestamp_ms, frame.index):
                        burst_buf.trigger(ev)
                    for ev, burst_frames in burst_buf.push(frame):
                        recorder.submit(ev, burst_frames)

                    if time.monotonic() - self._last_publish >= _STATUS_INTERVAL_S:
                        self._publish_status()
            finally:
                # Also when the stream broke down: those riders did finish
                for ev, burst_frames in burst_buf.flush_all():
                    recorder.submit(ev, burst_frames)

            read, total = self._status.frames_processed, self._status.total_frames
            if not self._stop_flag.is_set() and not source.is_live:
                if read == 0:
                    raise RuntimeError("No frames could be read from the video")
                if total and read < 0.9 * total:
                    self._warn(f"The video ended early: {read} of about {total} frames could be read")
        finally:
            source.release()
            if detector is not None:
                detector.close()
            if recorder is not None:
                recorder.finish()


# ── Global pipeline registry (one per race) ────────────────────────

_pipelines: dict[str, ProcessingPipeline] = {}
_lock = threading.Lock()


def _busy_message(pipe: ProcessingPipeline) -> str:
    if pipe.status.state == "stopping":
        return "The previous run is still stopping. Try again in a moment."
    return "Pipeline already running for this race"


def get_pipeline(race_id: str) -> ProcessingPipeline | None:
    return _pipelines.get(race_id)


def start_pipeline(race_id: str, session_factory, input_type: str, input_path: str, options: dict | None = None) -> ProcessingPipeline:
    """Start processing; RuntimeError while a previous run of this race hasn't fully ended."""
    with _lock:
        existing = _pipelines.get(race_id)
        if existing and existing.is_active:
            raise RuntimeError(_busy_message(existing))
        pipe = ProcessingPipeline(race_id, session_factory)
        pipe.start(input_type, input_path, options)
        _pipelines[race_id] = pipe
    return pipe


def stop_pipeline(race_id: str, wait: float | None = None) -> bool:
    """Stop the race's run; True when it has ended.

    Without *wait* this returns at once, and bibs of riders that already crossed
    are still read.  With *wait* it blocks for up to that many seconds and skips
    the reading that is left, so that the run ends quickly.
    """
    pipe = _pipelines.get(race_id)
    if pipe is None:
        return True
    pipe.stop(skip_ocr=wait is not None)
    if wait is not None:
        pipe.join(wait)
    return not pipe.is_active


def remove_pipeline(race_id: str) -> bool:
    """Forget the race's pipeline.  A run that is still active is stopped but stays
    registered (returns False): forgetting it would allow a second one next to it."""
    with _lock:
        pipe = _pipelines.get(race_id)
        if pipe is not None and pipe.is_active:
            pipe.stop(skip_ocr=True)
            return False
        _pipelines.pop(race_id, None)
        return True


def stop_all(wait: float = 10.0) -> bool:
    """Stop every run and wait for them together, for up to *wait* seconds (app shutdown)."""
    with _lock:
        pipes = [p for p in _pipelines.values() if p.is_active]
    for pipe in pipes:
        pipe.stop(skip_ocr=True)
    deadline = time.monotonic() + wait
    return all([pipe.join(max(0.0, deadline - time.monotonic())) for pipe in pipes])
