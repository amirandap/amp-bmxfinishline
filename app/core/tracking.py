"""Follows objects from frame to frame and gives each one a lasting id.

Implements the association scheme of ByteTrack (Zhang et al., ECCV 2022): confident
detections are matched first, then the weak ones, which may only continue an existing
track.  That keeps riders who are blurred or half hidden without inventing new ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

# How much position and speed may change from one frame to the next, and how precisely a
# detector places a box, as fractions of the object's height
_MOVE_NOISE = 0.05
_SPEED_NOISE = 0.01
_BOX_NOISE = 0.05

# Worst match cost (1 - overlap) for weak detections, and for tracks seen only once
_WEAK_MAX_COST = 0.5
_NEW_MAX_COST = 0.7


@dataclass
class _Track:
    track_id: int
    kind: int
    mean: np.ndarray  # 4 x 2: value and speed of centre x, centre y, width, height
    cov: np.ndarray  # 4 x 2 x 2: the four are filtered independently
    last_seen: int
    confirmed: bool
    lost: bool = False

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.mean[:, 0]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    @property
    def _scale(self) -> float:
        return max(1.0, self.mean[3, 0])

    def predict(self) -> None:
        if self.lost:
            self.mean[2:, 1] = 0.0  # a box half hidden at the end was shrinking; the rider isn't
        self.mean[:, 0] += self.mean[:, 1]
        step = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.cov = step @ self.cov @ step.T + np.diag(
            [(_MOVE_NOISE * self._scale) ** 2, (_SPEED_NOISE * self._scale) ** 2],
        )

    def correct(self, box: np.ndarray, frame: int) -> None:
        gain = self.cov[:, :, 0] / (self.cov[:, 0, 0] + (_BOX_NOISE * self._scale) ** 2)[:, None]
        self.mean += gain * (_centre_size(box) - self.mean[:, 0])[:, None]
        self.cov = self.cov - gain[:, :, None] * self.cov[:, None, 0, :]
        self.last_seen, self.confirmed, self.lost = frame, True, False


def _centre_size(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in *a* with every box in *b*."""
    a, b = a.reshape(-1, 4), b.reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    area_a, area_b = ((x[:, 2:] - x[:, :2]).prod(axis=1) for x in (a, b))
    return shared / np.maximum(area_a[:, None] + area_b[None] - shared, 1e-9)


class Tracker:
    """Call ``update`` once per frame, also for frames without detections."""

    def __init__(self, high: float, low: float, new: float, buffer: int, match: float):
        """*high*/*low*: confidence of the two rounds, *new*: needed to start a track,
        *buffer*: frames a hidden track is kept, *match*: worst cost in the first round."""
        self._high, self._low, self._new = high, low, new
        self._buffer, self._match = buffer, match
        self._tracks: list[_Track] = []
        self._frame = 0
        self._next_id = 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, kinds: np.ndarray) -> list[tuple[int, int]]:
        """[(index of the detection, track id)] for what is visible in this frame.

        Boxes are x1, y1, x2, y2.  Only things of the same *kind* are matched: a rider
        and their bicycle overlap, and would swap ids otherwise.
        """
        self._frame += 1
        for track in self._tracks:
            track.predict()

        strong = [i for i, s in enumerate(scores) if s >= self._high]
        weak = [i for i, s in enumerate(scores) if self._low <= s < self._high]
        known = [t for t in self._tracks if t.confirmed]
        fresh = [t for t in self._tracks if not t.confirmed]
        found: list[tuple[int, int]] = []

        def match(tracks: list[_Track], free: list[int], limit: float, use_score: bool):
            """Continue tracks; returns the tracks and detections that are left."""
            if not tracks or not free:
                return tracks, free
            quality = overlap(np.array([t.box for t in tracks]), boxes[free])
            if use_score:
                quality = quality * scores[free]
            cost = 1.0 - quality
            cost[np.array([t.kind for t in tracks])[:, None] != kinds[free][None]] = 1e6
            cost[cost > limit] = 1e6
            rows, columns = linear_sum_assignment(cost)
            pairs = [(r, c) for r, c in zip(rows, columns) if cost[r, c] <= limit]
            for r, c in pairs:
                tracks[r].correct(boxes[free[c]], self._frame)
                found.append((free[c], tracks[r].track_id))
            used_rows, used_columns = {r for r, _ in pairs}, {c for _, c in pairs}
            return (
                [t for i, t in enumerate(tracks) if i not in used_rows],
                [d for i, d in enumerate(free) if i not in used_columns],
            )

        left, strong = match(known, strong, self._match, True)
        left, _ = match([t for t in left if not t.lost], weak, _WEAK_MAX_COST, False)
        for track in left:
            track.lost = True
        ghosts, strong = match(fresh, strong, _NEW_MAX_COST, True)

        gone = {id(t) for t in ghosts}
        self._tracks = [
            t for t in self._tracks
            if id(t) not in gone and self._frame - t.last_seen <= self._buffer
        ]
        for i in strong:
            if scores[i] >= self._new:
                found_now = self._frame == 1  # nothing to compare the first frame with
                self._tracks.append(self._start(boxes[i], int(kinds[i]), found_now))
                if found_now:
                    found.append((i, self._tracks[-1].track_id))
        return found

    def _start(self, box: np.ndarray, kind: int, confirmed: bool) -> _Track:
        values = _centre_size(box)
        scale = max(1.0, values[3])
        cov = np.tile(np.diag([(2 * _BOX_NOISE * scale) ** 2, (10 * _SPEED_NOISE * scale) ** 2]), (4, 1, 1))
        track = _Track(
            self._next_id, kind, np.stack([values, np.zeros(4)], axis=1), cov, self._frame, confirmed,
        )
        self._next_id += 1
        return track
