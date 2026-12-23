"""Burst capture – ring buffer of recent frames + evidence persistence."""

from __future__ import annotations

import logging
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from app.core.ingest import Frame
from app.core.crossing import FinishEvent

logger = logging.getLogger(__name__)


class BurstBuffer:
    """Maintains a sliding window of recent frames so we can extract
    up to N_BEFORE + 1 + N_AFTER frames around a finish event.

    Frames are shared, not copied: nothing downstream may draw on them.
    """

    def __init__(self, frames_before: int = 10, frames_after: int = 10):
        self._before = frames_before
        self._after = frames_after
        self._buffer: deque[Frame] = deque(maxlen=frames_before + 1)
        # Events waiting for N_AFTER frames, oldest first
        self._pending: deque[tuple[FinishEvent, list[Frame]]] = deque()

    @property
    def frames_needed_after(self) -> int:
        return self._after

    def _is_complete(self, event: FinishEvent, frames: list[Frame]) -> bool:
        # Counted from the crossing frame, not from the burst's length: early in a
        # video there are fewer than N_BEFORE frames to go with it.
        return bool(frames) and frames[-1].index >= event.frame_index + self._after

    def push(self, frame: Frame) -> list[tuple[FinishEvent, list[Frame]]]:
        """Push a new frame; returns completed bursts (if any), in crossing order."""
        self._buffer.append(frame)
        for ev, frames in self._pending:
            if not self._is_complete(ev, frames):
                frames.append(frame)

        completed = []
        while self._pending and self._is_complete(*self._pending[0]):
            completed.append(self._pending.popleft())
        return completed

    def trigger(self, event: FinishEvent) -> None:
        """Register a finish event – start collecting its burst frames.

        Works before or after the crossing frame itself has been pushed.
        """
        first = event.frame_index - self._before
        self._pending.append((event, [f for f in self._buffer if f.index >= first]))

    def flush_all(self) -> list[tuple[FinishEvent, list[Frame]]]:
        """Return all pending bursts even if they don't have enough after-frames."""
        out = list(self._pending)
        self._pending.clear()
        return out


def write_jpeg(path: str, image: np.ndarray) -> None:
    """``cv2.imwrite`` that raises: it returns False on a full disk or a bad path."""
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not write image {path}")


def save_burst(
    event: FinishEvent,
    burst_frames: list[Frame],
    base_dir: str,
    race_id: str,
    run_id: str = "",
) -> tuple[str, str]:
    """Persist burst frames and crossing thumbnail to disk.

    Tracker ids restart with every run, so *run_id* keeps a second run of the same
    race from overwriting the evidence of the first.

    Returns (crossing_frame_path, burst_dir).
    """
    burst_dir = os.path.join(base_dir, race_id, run_id, f"track_{event.track_id}")
    Path(burst_dir).mkdir(parents=True, exist_ok=True)

    paths: dict[int, str] = {}
    for i, f in enumerate(burst_frames):
        paths[f.index] = os.path.join(burst_dir, f"frame_{i:04d}_ts{int(f.timestamp_ms)}.jpg")
        write_jpeg(paths[f.index], f.image)

    crossing_path = ""
    if paths:
        # The crossing frame itself, or the closest one when it isn't in the burst
        crossing_path = paths[min(paths, key=lambda index: abs(index - event.frame_index))]

    logger.info("Burst saved  track=%d  dir=%s  frames=%d", event.track_id, burst_dir, len(burst_frames))
    return crossing_path, burst_dir
