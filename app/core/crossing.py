"""Finish-line crossing detection logic."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.geometry import has_crossed, side_of_line
from app.core.types import Detection

logger = logging.getLogger(__name__)

# A track that starts this soon after a finished one vanished, in the same place,
# is the same rider under a new id.  Kept short: at race speed the next rider can
# be on the same spot a moment later.
_REAPPEAR_MS = 300.0
# A person and a bicycle can only belong together when they overlapped in at least
# this share of the frames that show both.
_PAIR_MIN_SHARE = 0.5
# Tracker ids are never reused within a run; forget the ones not seen for a while.
_FORGET_MS = 60_000.0


@dataclass
class FinishEvent:
    """Represents one rider crossing the finish line."""
    track_id: int
    timestamp_ms: float       # sub-frame interpolated when enabled
    frame_index: int
    detection: Detection
    interpolated: bool = False  # True when timestamp was sub-frame refined
    # The same rider's other track (person for a bicycle, bicycle for a person)
    partner_id: int | None = None


@dataclass
class _Rider:
    """One finisher and the tracks that turned out to be this rider."""
    track_ids: list[int]


@dataclass
class _Track:
    first_seen_ms: float
    first_box: Detection
    last_seen_ms: float
    last_box: Detection
    # Last position that was off the line, and when the track touched the line since
    side: float = 0.0
    side_ts: float = 0.0
    side_point: tuple[float, float] = (0.0, 0.0)
    touched: tuple[float, tuple[float, float]] | None = None
    person_votes: int = 0  # > 0: mostly a person, otherwise mostly a bicycle
    rider: _Rider | None = None  # set once finished

    @property
    def finished(self) -> bool:
        return self.rider is not None

    @property
    def is_person(self) -> bool:
        return self.person_votes > 0


@dataclass
class _Pair:
    """How a person track and a bicycle track moved relative to each other."""
    together: int = 0      # frames that show both
    overlapping: int = 0   # ... with the person on the bicycle
    matched: int = 0       # ... and each other's best fit in that frame


def _direction_matches(prev: float, curr: float, direction: str) -> bool:
    """Check whether the sign change satisfies the required crossing direction.

    pos_to_neg – rider was on the positive (left) side and moved to negative (right)
    neg_to_pos – rider was on the negative (right) side and moved to positive (left)
    any        – either direction accepted
    """
    if direction == "pos_to_neg":
        return prev > 0 and curr < 0
    if direction == "neg_to_pos":
        return prev < 0 and curr > 0
    return True  # "any"


def _overlap_xy(a: Detection, b: Detection) -> tuple[float, float]:
    return (
        max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)),
        max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1)),
    )


def overlap_ratio(a: Detection, b: Detection) -> float:
    """Intersection area over the area of the smaller box (0–1)."""
    w, h = _overlap_xy(a, b)
    smaller = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return w * h / smaller if smaller > 0 else 0.0


def _pair_overlap(person: Detection, bike: Detection) -> float:
    """How well a person box sits on a bicycle box (0–1).

    Measured against the smaller width and the smaller height separately: seen from
    the side a rider's box is tall and narrow and the bicycle's is low and wide, so
    even a perfect pair shares less than half of either area.
    """
    w, h = _overlap_xy(person, bike)
    min_w = min(person.x2 - person.x1, bike.x2 - bike.x1)
    min_h = min(person.y2 - person.y1, bike.y2 - bike.y1)
    return (w / min_w) * (h / min_h) if min_w > 0 and min_h > 0 else 0.0


class CrossingDetector:
    """Tracks which side of the finish line each track_id is on and fires
    events when a crossing is detected.

    Enforces:
      - each track_id can finish at most once
      - one event per rider, although YOLO tracks the person and the bicycle
      - optional cooldown between any two finish events
      - optional direction filter (pos_to_neg | neg_to_pos | any)
      - configurable reference point on the detection box
      - sub-frame timestamp interpolation for higher timing precision

    Duplicate suppression
    ---------------------
    A missed rider is worse than a duplicate row, so a crossing is only dropped
    with positive evidence that the rider already finished:

      - person + bicycle: the two boxes overlapped in most of the frames that showed
        both, and they are each other's best fit.  Matching is one-to-one, so two
        overlapping riders keep their own bicycle.
      - re-appeared: the finished track vanished and this one started right after
        it on the same spot.

    Two tracks of the same kind that were ever visible in the same frame are two
    riders, however much their boxes overlap.
    """

    def __init__(
        self,
        finish_line: list[list[float]],
        cooldown_seconds: float = 0.0,
        crossing_direction: str = "any",
        crossing_point: str = "bottom_center",
        interpolate_timestamp: bool = True,
        dedup_overlap: float = 0.5,
        line_margin: float | None = None,
    ):
        self._finish_line = finish_line
        self._cooldown_ms = cooldown_seconds * 1000.0
        self._direction = crossing_direction
        self._crossing_point = crossing_point
        self._interpolate = interpolate_timestamp
        self._dedup_overlap = dedup_overlap
        self._line_margin = line_margin
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._pairs: dict[tuple[int, int], _Pair] = {}  # (person id, bicycle id)
        # timestamp of last global finish event
        self._last_event_ts: float = -1e9
        self._last_prune_ts: float | None = None

    def _ref_point(self, det: Detection) -> tuple[float, float]:
        return det.crossing_point(self._crossing_point)

    def update(
        self,
        detections: list[Detection],
        timestamp_ms: float,
        frame_index: int,
    ) -> list[FinishEvent]:
        """Feed detections for one frame; return any new FinishEvents, first to cross first."""
        for det in detections:
            self._see(det, timestamp_ms)
        if self._dedup_overlap > 0:
            self._compare_people_and_bikes(detections)

        crossings: list[tuple[float, bool, Detection]] = []
        for det in detections:
            crossed = self._advance(det, timestamp_ms)
            if crossed is not None:
                crossings.append((*crossed, det))
        # Two riders crossing within one frame are ordered by their interpolated times
        crossings.sort(key=lambda c: c[0])

        events: list[FinishEvent] = []
        partners = self._match_people_to_bikes() if crossings else {}
        for refined_ts, interpolated, det in crossings:
            tid = det.track_id
            track = self._tracks[tid]

            rider = self._already_finished_as(tid, partners.get(tid, []))
            if rider is not None:
                track.rider = rider
                rider.track_ids.append(tid)
                logger.info("Duplicate crossing dropped  track=%d  same rider as %s", tid, rider.track_ids[:-1])
                continue

            if self._cooldown_ms and (timestamp_ms - self._last_event_ts) < self._cooldown_ms:
                logger.info("Crossing suppressed by cooldown  track=%d  ts=%.1f", tid, timestamp_ms)
                continue

            track.rider = _Rider([tid])
            self._last_event_ts = timestamp_ms
            events.append(FinishEvent(
                track_id=tid,
                timestamp_ms=refined_ts,
                frame_index=frame_index,
                detection=det,
                interpolated=interpolated,
                partner_id=max(
                    partners.get(tid, []), key=lambda o: self._tracks[o].last_seen_ms, default=None,
                ),
            ))
            logger.info(
                "FINISH  track=%d  ts=%.3f ms  interpolated=%s  pos=(%.0f,%.0f)",
                tid, refined_ts, interpolated, *self._ref_point(det),
            )

        self._prune(timestamp_ms)
        return events

    # ── Per-track state ────────────────────────────────────────────

    def _see(self, det: Detection, ts: float) -> None:
        track = self._tracks.get(det.track_id)
        if track is None:
            track = self._tracks[det.track_id] = _Track(ts, det, ts, det)
        track.last_seen_ms = ts
        track.last_box = det
        track.person_votes += 1 if det.class_id == 0 else -1

    def _advance(self, det: Detection, ts: float) -> tuple[float, bool] | None:
        """Move the track to its new position; return (crossing time, interpolated) if it crossed."""
        track = self._tracks[det.track_id]
        if track.finished:
            return None

        point = self._ref_point(det)
        curr = side_of_line(*point, self._finish_line)
        if curr == 0.0:
            # On the line: keep the side it came from, or the crossing would be lost
            if track.side != 0.0 and track.touched is None:
                track.touched = (ts, point)
            return None

        prev, prev_ts, prev_point, touched = track.side, track.side_ts, track.side_point, track.touched
        track.side, track.side_ts, track.side_point, track.touched = curr, ts, point, None

        if not has_crossed(prev, curr):
            return None

        if not _direction_matches(prev, curr, self._direction):
            # Not finished: the rider may cross again in the correct direction
            # (e.g. practice run in wrong direction).
            logger.debug("Crossing suppressed by direction filter  track=%d", det.track_id)
            return None

        # ── Sub-frame timestamp interpolation ─────────────────────────
        # Linear interpolation: find the fraction of the frame interval at which
        # side == 0, weighted by the distances on both sides.
        #
        #   t_cross = t_prev + (t_curr - t_prev) × |prev| / (|prev| + |curr|)
        #
        # This reduces timing error from ±(1 frame) to near-zero for
        # uniform-speed motion, matching the standard sports-timing approach.
        if touched is not None:
            cross_ts, cross_point = touched
        else:
            alpha = abs(prev) / (abs(prev) + abs(curr))
            cross_ts = prev_ts + alpha * (ts - prev_ts)
            cross_point = (
                prev_point[0] + alpha * (point[0] - prev_point[0]),
                prev_point[1] + alpha * (point[1] - prev_point[1]),
            )

        if not self._within_line(cross_point):
            logger.debug("Crossing outside the finish line's end points ignored  track=%d", det.track_id)
            return None
        return (cross_ts, True) if self._interpolate else (ts, False)

    def _within_line(self, point: tuple[float, float]) -> bool:
        if self._line_margin is None:
            return True
        (x1, y1), (x2, y2) = self._finish_line
        dx, dy = x2 - x1, y2 - y1
        t = ((point[0] - x1) * dx + (point[1] - y1) * dy) / (dx * dx + dy * dy)
        return -self._line_margin <= t <= 1.0 + self._line_margin

    def _prune(self, ts: float) -> None:
        if self._last_prune_ts is None:
            self._last_prune_ts = ts
        if ts - self._last_prune_ts < _FORGET_MS:
            return
        self._last_prune_ts = ts
        self._tracks = {
            tid: t for tid, t in self._tracks.items() if ts - t.last_seen_ms < _FORGET_MS
        }
        self._pairs = {
            ids: pair for ids, pair in self._pairs.items() if all(tid in self._tracks for tid in ids)
        }

    # ── One event per rider ────────────────────────────────────────

    def _compare_people_and_bikes(self, detections: list[Detection]) -> None:
        """Pair every person in this frame with at most one bicycle and remember it."""
        people = [d for d in detections if self._tracks[d.track_id].is_person]
        bikes = [d for d in detections if not self._tracks[d.track_id].is_person]
        misfit: dict[tuple[int, int], float] = {}
        for p in people:
            for b in bikes:
                pair = self._pairs.setdefault((p.track_id, b.track_id), _Pair())
                pair.together += 1
                if _pair_overlap(p, b) > self._dedup_overlap:
                    pair.overlapping += 1
                    # Rider above the middle of the bicycle, feet just above its wheels.
                    # Squared, so that the total is lowest when nobody is paired across.
                    dx = ((p.x1 + p.x2) - (b.x1 + b.x2)) / 2.0 / (b.x2 - b.x1)
                    dy = (p.y2 - b.y2) / (b.y2 - b.y1)
                    misfit[p.track_id, b.track_id] = dx * dx + dy * dy

        matches: dict[int, int] = {}
        for pid, bid in sorted(misfit, key=misfit.get):
            if pid not in matches and bid not in matches.values():
                matches[pid] = bid
        # Best-first can leave two riders with each other's bicycle; swap those back
        for p1 in matches:
            for p2 in matches:
                b1, b2 = matches[p1], matches[p2]
                if p1 == p2 or (p1, b2) not in misfit or (p2, b1) not in misfit:
                    continue
                if misfit[p1, b2] + misfit[p2, b1] < misfit[p1, b1] + misfit[p2, b2]:
                    matches[p1], matches[p2] = b2, b1

        for ids in matches.items():
            self._pairs[ids].matched += 1

    def _match_people_to_bikes(self) -> dict[int, list[int]]:
        """Decide who rides which bicycle, from everything seen so far: {id: ids of the other kind}.

        Usually one id.  It is several when the tracker gave the same bicycle (or
        person) a new id on the way: those were never visible together.
        """
        candidates = [
            ids for ids, pair in self._pairs.items()
            if pair.matched and pair.overlapping >= _PAIR_MIN_SHARE * pair.together
        ]
        matched: list[tuple[int, int]] = []
        for pid, bid in sorted(candidates, key=lambda ids: -self._pairs[ids].matched):
            if not any(
                (p == pid and self._seen_together(b, bid)) or (b == bid and self._seen_together(p, pid))
                for p, b in matched
            ):
                matched.append((pid, bid))

        partners: dict[int, list[int]] = {}
        for pid, bid in matched:
            partners.setdefault(pid, []).append(bid)
            partners.setdefault(bid, []).append(pid)
        return partners

    def _already_finished_as(self, tid: int, partners: list[int]) -> _Rider | None:
        """The finished rider this track belongs to, or None for a new finisher."""
        if self._dedup_overlap <= 0:
            return None

        for partner in partners:
            rider = self._tracks[partner].rider
            if rider is not None and not self._is_someone_else(tid, rider):
                return rider

        track = self._tracks[tid]
        for other_id, other in self._tracks.items():
            if other_id == tid or not other.finished:
                continue
            gap = track.first_seen_ms - other.last_seen_ms
            if (
                0 < gap <= _REAPPEAR_MS
                and overlap_ratio(track.first_box, other.last_box) > self._dedup_overlap
                and not self._is_someone_else(tid, other.rider)
            ):
                return other.rider
        return None

    def _is_someone_else(self, tid: int, rider: _Rider) -> bool:
        """True when *rider* already has a track of this kind that was visible together with *tid*."""
        kind = self._tracks[tid].is_person
        return any(
            self._tracks[other].is_person == kind and self._seen_together(tid, other)
            for other in rider.track_ids if other in self._tracks
        )

    def _seen_together(self, a: int, b: int) -> bool:
        ta, tb = self._tracks[a], self._tracks[b]
        return ta.last_seen_ms >= tb.first_seen_ms and tb.last_seen_ms >= ta.first_seen_ms
