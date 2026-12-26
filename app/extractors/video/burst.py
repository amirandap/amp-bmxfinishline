"""Burst capture – ring buffer of the frames around a crossing."""

from __future__ import annotations

from collections import deque

from app.core.types import Candidate as FinishEvent, Frame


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
