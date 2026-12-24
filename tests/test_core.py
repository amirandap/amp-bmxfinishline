"""Tests for geometry, crossing, burst, OCR, ingest and detection."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest
import yaml

from app.config import AppConfig, OcrConfig, RtmpConfig
from app.core import ingest, ocr
from app.core.burst import BurstBuffer, save_burst
from app.core.crossing import CrossingDetector, FinishEvent
from app.core.ingest import FileSource, Frame, RtmpSource
from app.core.geometry import point_in_polygon, side_of_line, has_crossed, bbox_bottom_center
from app.core.ocr import fuse_readings, _parse_bib
from app.core.types import Detection


# ═══════════════════════════════════════════════════════════════════
# Geometry tests
# ═══════════════════════════════════════════════════════════════════

class TestPointInPolygon:
    """Ray-casting point-in-polygon."""

    SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]

    def test_inside(self):
        assert point_in_polygon(5, 5, self.SQUARE) is True

    def test_outside(self):
        assert point_in_polygon(15, 5, self.SQUARE) is False

    def test_on_edge(self):
        # Edge behaviour is implementation-defined; just ensure no crash
        result = point_in_polygon(0, 5, self.SQUARE)
        assert isinstance(result, bool)

    def test_outside_above(self):
        assert point_in_polygon(5, -1, self.SQUARE) is False

    def test_triangle(self):
        tri = [[0, 0], [10, 0], [5, 10]]
        assert point_in_polygon(5, 5, tri) is True
        assert point_in_polygon(0, 10, tri) is False

    def test_degenerate_polygon(self):
        # Fewer than 3 points → always False
        assert point_in_polygon(0, 0, [[0, 0], [1, 1]]) is False

    def test_complex_polygon(self):
        # L-shape
        poly = [[0, 0], [5, 0], [5, 5], [10, 5], [10, 10], [0, 10]]
        assert point_in_polygon(2, 2, poly) is True   # inside bottom-left
        assert point_in_polygon(8, 8, poly) is True    # inside top-right
        assert point_in_polygon(8, 2, poly) is False   # outside upper-right cutout


class TestSideOfLine:
    """Cross-product sign relative to a directed line."""

    LINE = [[0, 0], [10, 0]]  # horizontal line along x-axis

    def test_above_is_positive(self):
        # Point above → left of left-to-right line → positive
        assert side_of_line(5, 5, self.LINE) > 0

    def test_below_is_negative(self):
        assert side_of_line(5, -5, self.LINE) < 0

    def test_on_line_is_zero(self):
        assert side_of_line(5, 0, self.LINE) == 0.0

    def test_vertical_line(self):
        vline = [[5, 0], [5, 10]]
        assert side_of_line(0, 5, vline) > 0   # left of upward line
        assert side_of_line(10, 5, vline) < 0  # right


class TestHasCrossed:
    def test_sign_change(self):
        assert has_crossed(1.0, -1.0) is True
        assert has_crossed(-3.0, 5.0) is True

    def test_no_change(self):
        assert has_crossed(1.0, 2.0) is False
        assert has_crossed(-1.0, -2.0) is False

    def test_zero_not_a_crossing(self):
        assert has_crossed(0.0, 1.0) is False
        assert has_crossed(1.0, 0.0) is False
        assert has_crossed(0.0, 0.0) is False


class TestBboxBottomCenter:
    def test_simple(self):
        cx, cy = bbox_bottom_center(10, 20, 30, 40)
        assert cx == 20.0
        assert cy == 40.0


# ═══════════════════════════════════════════════════════════════════
# Crossing detection integration
# ═══════════════════════════════════════════════════════════════════

class TestCrossingDetector:
    def test_single_crossing(self):
        from app.core.crossing import CrossingDetector

        finish = [[0, 50], [100, 50]]  # horizontal line at y=50
        cd = CrossingDetector(finish, cooldown_seconds=0.0)

        # First frame: rider above line (y=30)
        det1 = Detection(track_id=1, x1=40, y1=10, x2=60, y2=30, confidence=0.9, class_id=0)
        events = cd.update([det1], timestamp_ms=0.0, frame_index=0)
        assert len(events) == 0

        # Second frame: rider below line (y=70)
        det2 = Detection(track_id=1, x1=40, y1=50, x2=60, y2=70, confidence=0.9, class_id=0)
        events = cd.update([det2], timestamp_ms=33.0, frame_index=1)
        assert len(events) == 1
        assert events[0].track_id == 1

    def test_no_double_finish(self):
        from app.core.crossing import CrossingDetector

        finish = [[0, 50], [100, 50]]
        cd = CrossingDetector(finish, cooldown_seconds=0.0)

        det_above = Detection(track_id=1, x1=40, y1=10, x2=60, y2=30, confidence=0.9, class_id=0)
        det_below = Detection(track_id=1, x1=40, y1=50, x2=60, y2=70, confidence=0.9, class_id=0)

        cd.update([det_above], 0.0, 0)
        cd.update([det_below], 33.0, 1)
        # Track 1 already finished – moving back shouldn't trigger again
        events = cd.update([det_above], 66.0, 2)
        assert len(events) == 0

    def test_cooldown_suppresses(self):
        from app.core.crossing import CrossingDetector

        finish = [[0, 50], [100, 50]]
        cd = CrossingDetector(finish, cooldown_seconds=5.0)

        # Track 1 crosses
        cd.update(
            [Detection(track_id=1, x1=40, y1=10, x2=60, y2=30, confidence=0.9, class_id=0)],
            0.0, 0,
        )
        cd.update(
            [Detection(track_id=1, x1=40, y1=50, x2=60, y2=70, confidence=0.9, class_id=0)],
            33.0, 1,
        )

        # Track 2 crosses within cooldown window → suppressed
        cd.update(
            [Detection(track_id=2, x1=40, y1=10, x2=60, y2=30, confidence=0.9, class_id=0)],
            100.0, 3,
        )
        events = cd.update(
            [Detection(track_id=2, x1=40, y1=50, x2=60, y2=70, confidence=0.9, class_id=0)],
            133.0, 4,
        )
        assert len(events) == 0  # within 5s cooldown


# ── Simulated riders ───────────────────────────────────────────────
# Side-on camera, vertical finish line at x=500, riders move left to right.

PERSON, BIKE = 0, 1
LINE_X = 500.0
VERTICAL = [[LINE_X, 0], [LINE_X, 1000]]


def person(tid, x, y=600.0):
    """Tall narrow box; *x* is the middle, *y* the ground."""
    return Detection(tid, x - 35, y - 180, x + 35, y - 25, 0.9, PERSON)


def bike(tid, x, y=600.0):
    return Detection(tid, x - 85, y - 105, x + 85, y, 0.9, BIKE)


def box(tid, x, cls=PERSON):
    return Detection(tid, x - 50, 400, x + 50, 600, 0.9, cls)


def run(frames, fps=30.0, **kwargs):
    """Feed lists of detections; return all events."""
    cd = CrossingDetector(VERTICAL, **kwargs)
    events = []
    for i, dets in enumerate(frames):
        events += cd.update(dets, i * 1000.0 / fps, i)
    return events


class TestCloseFinishers:
    def test_two_riders_100ms_apart_both_finish(self):
        # Fails with the old 2 s global cooldown: the second rider is gone for good
        frames = [[box(1, 300 + 20 * i), box(2, 240 + 20 * i)] for i in range(25)]
        events = run(frames)
        assert [e.track_id for e in events] == [1, 2]
        assert events[1].timestamp_ms - events[0].timestamp_ms == pytest.approx(100.0)

    def test_same_frame_ordered_by_interpolated_time(self):
        # Track 9 is listed first but crosses later within the same frame
        events = run([[box(9, 482), box(4, 498)], [box(9, 502), box(4, 518)]])
        assert [e.track_id for e in events] == [4, 9]
        assert events[0].timestamp_ms < events[1].timestamp_ms

    @pytest.mark.parametrize("gap", [10, 30, 60])
    def test_overlapping_riders_of_the_same_kind_are_two(self, gap):
        frames = [[box(1, 300 + 20 * i), box(2, 300 - gap + 20 * i)] for i in range(25)]
        assert [e.track_id for e in run(frames)] == [1, 2]

    def test_rider_arriving_where_the_last_one_vanished(self):
        # 1 is lost right after the line; 2 comes from behind and is on the same spot 200 ms later
        frames = [[box(1, 440 + 20 * i)] for i in range(5)]
        frames += [[box(2, 300 + 20 * i)] for i in range(15)]
        assert [e.track_id for e in run(frames)] == [1, 2]


class TestOneEventPerRider:
    @pytest.mark.parametrize("bike_lead", [-50, -10, 0, 10, 50])
    def test_person_and_bicycle(self, bike_lead):
        # A lead of 50 px puts the bicycle over the line frames before its rider (or after)
        frames = [[person(1, 300 + 20 * i), bike(2, 300 + bike_lead + 20 * i)] for i in range(25)]
        events = run(frames)
        assert len(events) == 1
        assert {events[0].track_id, events[0].partner_id} == {1, 2}

    def test_disabled(self):
        frames = [[person(1, 300 + 20 * i), bike(2, 300 + 20 * i)] for i in range(25)]
        assert len(run(frames, dedup_overlap=0)) == 2

    def test_bicycle_is_lost_before_its_rider_crosses(self):
        frames = []
        for i in range(25):
            dets = [person(1, 300 + 20 * i)]
            if 340 + 20 * i <= 520:
                dets.append(bike(2, 340 + 20 * i))
            frames.append(dets)
        assert [e.track_id for e in run(frames)] == [2]

    def test_bicycle_gets_a_new_id_before_the_line(self):
        frames = [
            [person(1, 300 + 20 * i), bike(2 if i < 7 else 7, 310 + 20 * i)] for i in range(25)
        ]
        assert len(run(frames)) == 1

    @pytest.mark.parametrize("gap", [15, 40, 70, 100])
    @pytest.mark.parametrize("bike_lead", [-15, 0, 15])
    def test_two_overlapping_riders_with_bicycles(self, gap, bike_lead):
        frames = []
        for i in range(30):
            a, b = 300 + 20 * i, 300 - gap + 20 * i
            frames.append([
                person(1, a), person(2, b, 590), bike(3, a + bike_lead), bike(4, b + bike_lead, 590),
            ])
        events = run(frames)
        assert len(events) == 2
        # One track of each rider, not both of one
        assert len({e.track_id % 2 for e in events}) == 2

    def test_second_riders_bicycle_is_hidden_behind_the_first(self):
        frames = [
            [person(1, 300 + 20 * i), bike(3, 305 + 20 * i), person(2, 260 + 20 * i, 590)]
            for i in range(30)
        ]
        events = run(frames)
        assert len(events) == 2
        assert events[1].track_id == 2

    def test_hidden_rider_in_front(self):
        # The far rider leads; only their torso is seen above the near rider's bicycle
        frames = [
            [person(1, 300 + 20 * i), bike(3, 305 + 20 * i), person(2, 340 + 20 * i, 590)]
            for i in range(30)
        ]
        events = run(frames)
        assert len(events) == 2
        assert events[0].track_id == 2

    def test_overtaking_a_finished_bicycle_is_a_new_rider(self):
        # 1 (only the bicycle was detected) rolls out behind the line; 2 catches up with it there
        frames = [[bike(1, 440 + 8 * i), person(2, 180 + 25 * i)] for i in range(20)]
        assert [e.track_id for e in run(frames)] == [1, 2]

    def test_five_riders_in_a_bunch(self):
        frames = []
        for i in range(45):
            dets = []
            for r in range(5):
                x, y = 400 - 60 * r + 18 * i, 600 - 8 * r
                dets += [person(10 + r, x, y), bike(20 + r, x + 6, y)]
            frames.append(dets)
        events = run(frames)
        assert [e.track_id % 10 for e in events] == [0, 1, 2, 3, 4]

    @pytest.mark.parametrize("fps,speed,gap", [(30, 20, 60), (60, 8, 30), (120, 4, 45)])
    def test_follower_first_seen_where_the_finisher_vanished(self, fps, speed, gap):
        # A finisher leaves the ROI right behind the line; only then is the next rider detected
        frames = []
        for i in range(90):
            x = 300 + speed * i
            frames.append([box(1, x)] if x <= 510 + speed else [box(2, x - gap)])
        assert [e.track_id for e in run(frames, fps)] == [1, 2]

    def test_marshal_standing_on_the_line(self):
        # The marshal's own jitter counts once; passing bicycles are not "their" bicycle
        jitter = [-3, 2, -1, 4, 1, -4, 3, -2]
        frames = []
        for k in range(4):
            frames += [[box(99, 500 + jitter[i]), bike(10 + k, 430 + 20 * i)] for i in range(8)]
            frames += [[box(99, 500 + jitter[i % 8])] for i in range(20)]
        assert [e.track_id for e in run(frames)][1:] == [10, 11, 12, 13]

    def test_bicycle_of_one_rider_and_person_of_the_next(self):
        # Rider 1 is only detected as a bicycle, rider 2, half a length behind, only as a person
        frames = [[bike(1, 300 + 20 * i), person(2, 240 + 20 * i)] for i in range(25)]
        assert [e.track_id for e in run(frames)] == [1, 2]

    def test_reappearing_on_the_line_under_a_new_id(self):
        # Lost just behind the line, found again 2 frames later with a slightly different box
        # (rolling slowly: 2 px per frame)
        frames = [[box(1, 497)], [box(1, 499)], [box(1, 501)], [], [box(5, 499)], [box(5, 503)]]
        assert [e.track_id for e in run(frames)] == [1]


class TestHiddenCrossing:
    """Something stands on the line; the rider comes out behind it under a new id."""

    @staticmethod
    def frames(make, fps=30, hidden_ms=200, new_ids=True, speed=600.0):
        out, half = [], hidden_ms / 2
        for i in range(int(fps * 1.6)):
            t = i * 1000 / fps
            x = 500 + speed * (t - 800) / 1000
            out.append([] if abs(t - 800) < half else make(x, t > 800 and new_ids))
        return out

    @pytest.mark.parametrize("fps", [30, 60, 120, 240])
    @pytest.mark.parametrize("hidden_ms", [100, 400, 1000])
    def test_person(self, fps, hidden_ms):
        event, = run(self.frames(lambda x, new: [box(2 if new else 1, x)], fps, hidden_ms), fps)
        assert event.track_id == 2 and event.former_ids == (1,)
        assert event.observed is False
        assert event.timestamp_ms == pytest.approx(800, abs=1)

    @pytest.mark.parametrize("fps", [30, 120])
    def test_person_and_bicycle_are_still_one_rider(self, fps):
        def rider(x, new):
            return [person(2 if new else 1, x), bike(4 if new else 3, x + 5)]
        event, = run(self.frames(rider, fps), fps)
        assert {event.track_id, event.partner_id} == {2, 4}
        assert set(event.former_ids) == {1, 3}

    def test_bicycle_finished_before_its_rider_was_hidden(self):
        def rider(x, new):
            return [person(2 if new else 1, x), bike(3, x + 5)]
        frames = self.frames(rider)
        for i in range(len(frames)):  # the bicycle itself is never hidden
            frames[i] = frames[i] or [bike(3, 500 + 600 * (i / 30 - 0.8) + 5)]
        assert len(run(frames)) == 1

    def test_two_hidden_riders(self):
        def pair(x, new):
            return [box(12 if new else 2, x), box(11 if new else 1, x - 90)]
        events = run(self.frames(pair, hidden_ms=400))
        assert [(e.track_id, e.former_ids) for e in events] == [(12, (2,)), (11, (1,))]

    def test_same_id_needs_no_joining(self):
        event, = run(self.frames(lambda x, new: [box(1, x)]))
        assert event.observed is True

    def test_track_that_starts_beyond_the_line_is_nobody(self):
        assert run([[box(1, 520 + 20 * i)] for i in range(20)]) == []

    def test_somebody_who_turned_back(self):
        frames = [[box(1, 300 + 20 * i)] for i in range(9)] + [[box(1, 460 - 20 * i)] for i in range(9)]
        frames += [[box(2, 520 + 20 * i)] for i in range(10)]
        assert run(frames) == []

    def test_rider_coming_the_other_way(self):
        frames = [[box(1, 300 + 20 * i)] for i in range(9)] + [[]] * 3
        frames += [[box(2, 540 - 2 * i)] for i in range(10)]
        assert run(frames) == []

    def test_too_far_for_the_time_that_passed(self):
        frames = [[box(1, 100 + 5 * i)] for i in range(9)] + [[]]
        frames += [[box(2, 700 + 5 * i)] for i in range(10)]
        assert run(frames) == []

    def test_finisher_with_a_new_id_is_not_the_follower(self):
        # 1 finishes and becomes 3 behind the line, while 2 is hidden before it and comes back as 2
        frames = []
        for i in range(30):
            x = 380 + 20 * i
            dets = [box(1 if i < 8 else 3, x)] if i != 8 else []
            if not 6 <= i <= 9:
                dets.append(box(2, x - 120))
            frames.append(dets)
        assert [e.track_id for e in run(frames)] == [1, 2]

    def test_wrong_direction_stays_filtered(self):
        frames = self.frames(lambda x, new: [box(2 if new else 1, x)])
        assert len(run(frames, crossing_direction="pos_to_neg")) + len(
            run(frames, crossing_direction="neg_to_pos")) == 1


class TestLine:
    def test_point_exactly_on_the_line(self):
        events = run([[box(1, 480)], [box(1, 500)], [box(1, 520)]])
        assert len(events) == 1
        assert events[0].timestamp_ms == pytest.approx(1000 / 30)

    def test_touching_the_line_and_going_back(self):
        assert run([[box(1, 480)], [box(1, 500)], [box(1, 480)]]) == []

    @pytest.mark.parametrize("margin,expected", [(None, 1), (0.0, 0), (0.5, 1)])
    def test_extension_of_the_line(self, margin, expected):
        cd = CrossingDetector([[500, 0], [500, 500]], line_margin=margin)
        cd.update([box(1, 480)], 0, 0)  # bottom of the box is at y=600
        assert len(cd.update([box(1, 520)], 33, 1)) == expected

    def test_inside_the_line_with_margin(self):
        cd = CrossingDetector(VERTICAL, line_margin=0.0)
        cd.update([box(1, 480)], 0, 0)
        assert len(cd.update([box(1, 520)], 33, 1)) == 1


# ═══════════════════════════════════════════════════════════════════
# Burst
# ═══════════════════════════════════════════════════════════════════

def _frame(i, image=None, detections=None):
    return Frame(image if image is not None else np.zeros((20, 20, 3), np.uint8), i * 33.0, i, detections)


def _event(i, tid=1, det=None):
    return FinishEvent(tid, i * 33.0, i, det or box(tid, 500))


class TestBurst:
    def _collect(self, before, after, crossing, n=30, push_first=False):
        buf, done = BurstBuffer(before, after), {}
        for i in range(n):
            if push_first:
                for ev, frames in buf.push(_frame(i)):
                    done[ev.track_id] = (i, [f.index for f in frames])
            for tid, c in enumerate(crossing):
                if c == i:
                    buf.trigger(_event(i, tid))
            if not push_first:
                for ev, frames in buf.push(_frame(i)):
                    done[ev.track_id] = (i, [f.index for f in frames])
        return done

    def test_full_burst(self):
        assert self._collect(3, 2, [10])[0] == (12, [7, 8, 9, 10, 11, 12])

    def test_early_crossing_does_not_collect_extra_frames_after(self):
        assert self._collect(10, 2, [1])[0] == (3, [0, 1, 2, 3])

    @pytest.mark.parametrize("push_first", [False, True])
    def test_no_frames_after(self, push_first):
        assert self._collect(2, 0, [10], push_first=push_first)[0][1] == [8, 9, 10]

    def test_only_the_crossing_frame(self):
        assert self._collect(0, 0, [10])[0] == (10, [10])

    def test_complete_in_crossing_order(self):
        assert list(self._collect(10, 3, [2, 3, 15])) == [0, 1, 2]

    def test_two_runs_do_not_share_a_folder(self, tmp_path):
        frames = [_frame(i) for i in range(3)]
        first, dir1 = save_burst(_event(1), frames, str(tmp_path), "race", "run_a")
        second, dir2 = save_burst(_event(1), frames, str(tmp_path), "race", "run_b")
        assert dir1 != dir2
        assert first.endswith("frame_0001_ts33.jpg") and os.path.isfile(first) and os.path.isfile(second)

    def test_failed_write_is_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cv2, "imwrite", lambda *a: False)
        with pytest.raises(OSError):
            save_burst(_event(0), [_frame(0)], str(tmp_path), "race")


# ═══════════════════════════════════════════════════════════════════
# OCR fusion tests
# ═══════════════════════════════════════════════════════════════════

class TestParseBib:
    @pytest.mark.parametrize("text,bib", [("123", "123"), ("bib #42!", "42"), ("No 7", "7"), ("BOSS 12", "12")])
    def test_plain_number(self, text, bib):
        assert _parse_bib(text, 3) == (bib, True)

    @pytest.mark.parametrize("text", ["abc", "BOSS", "SOLO", "", "B", "GBR1"])
    def test_no_number(self, text):
        assert _parse_bib(text, 3) is None

    @pytest.mark.parametrize("text,suggestion", [
        ("1234", "1234"), ("12345678901", "12345678"),  # longer than any bib
        ("4O", "40"), ("I2", "12"), ("8I2", "812"), ("12S", "125"),  # letters as digits
        ("B12", "12"), ("G7", "7"), ("S5", "5"), ("123B", "123"),  # class letters
        ("1 2", "12"), ("12 34", "12"), ("12-34", "12"),  # one number or two?
    ])
    def test_guesses_are_suggestions(self, text, suggestion):
        assert _parse_bib(text, 3) == (suggestion, False)


class TestFuseReadings:
    def test_clear_winner(self):
        readings = [("42", 0.9), ("42", 0.85), ("42", 0.8), ("17", 0.3)]
        result = fuse_readings(readings)
        assert result.bib == "42"
        assert result.confidence > 0.8

    def test_empty_readings(self):
        result = fuse_readings([])
        assert result.bib is None
        assert result.confidence == 0.0

    def test_tie_broken_by_total_score(self):
        readings = [("1", 0.9), ("2", 0.8)]
        result = fuse_readings(readings)
        assert result.bib == "1"  # higher confidence wins

    def test_multiple_candidates_returned(self):
        readings = [("10", 0.9), ("20", 0.8), ("30", 0.7), ("40", 0.6)]
        result = fuse_readings(readings, top_n=3)
        assert len(result.candidates) == 3

    def test_repeated_low_vs_single_high(self):
        # Many low-confidence readings of "99" vs one high-confidence "7"
        readings = [("99", 0.3), ("99", 0.3), ("99", 0.3), ("99", 0.3), ("7", 0.95)]
        result = fuse_readings(readings)
        # Total score for 99 = 1.2, for 7 = 0.95  → 99 wins by total weight
        assert result.bib == "99"

    def test_lucky_reading_among_disagreement_is_not_trusted(self):
        readings = [("7", 0.95), ("12", 0.5), ("31", 0.45), ("4", 0.5), ("88", 0.4)]
        result = fuse_readings(readings)
        assert result.bib == "7"
        assert result.confidence < 0.55
        assert not result.corroborated

    def test_part_of_a_number_does_not_beat_the_number(self):
        # Real run: rider 88 was stored as 8, AUTO_OK at 0.80.  8 = 2.886, 88 = 2.879
        result = fuse_readings([("8", 0.962)] * 3 + [("88", 2.879 / 3)] * 3)
        assert result.candidates == [{"bib": "8", "score": 2.886}, {"bib": "88", "score": 2.879}]
        assert result.bib == "88"
        assert result.ambiguous
        assert result.confidence < 0.55

    def test_near_tie_of_different_numbers_is_ambiguous(self):
        result = fuse_readings([("42", 0.95)] * 4 + [("17", 0.93)] * 4)
        assert result.ambiguous and result.confidence < 0.55

    def test_clear_margin_is_not_ambiguous(self):
        result = fuse_readings([("42", 0.95)] * 6 + [("17", 0.9)] * 2)
        assert (result.bib, result.ambiguous, result.confidence) == ("42", False, 0.95)

    def test_longer_number_with_some_support_makes_the_part_doubtful(self):
        result = fuse_readings([("12", 0.9)] * 10 + [("123", 0.9)] * 4)
        assert result.bib == "12" and result.ambiguous
        assert result.confidence < 0.9

    def test_stray_long_misread_does_not_override(self):
        result = fuse_readings([("12", 0.9)] * 5 + [("123", 0.99)])
        assert (result.bib, result.ambiguous, result.confidence) == ("12", False, 0.9)

    def test_partial_readings_hardly_hurt_the_full_number(self):
        result = fuse_readings([("123", 0.9)] * 6 + [("12", 0.9)] * 2 + [("23", 0.9)] * 2)
        assert (result.bib, result.ambiguous, result.confidence) == ("123", False, 0.9)

    def test_the_longest_of_several_parts_wins(self):
        result = fuse_readings([("1", 0.9)] * 4 + [("12", 0.9)] * 3 + [("123", 0.9)] * 3)
        assert result.bib == "123" and result.ambiguous


# ═══════════════════════════════════════════════════════════════════
# OCR: engine and crops
# ═══════════════════════════════════════════════════════════════════

class FakeEngine:
    """Reads the bib painted into the picture: the blue channel holds the number."""

    def __init__(self, read=None):
        self.images = []
        self._read = read or self._paint

    def ensure_ready(self):
        return "fake"

    @staticmethod
    def _paint(image):
        value = int(image[..., 0].max())
        return [(str(value), 0.9)] if value else []

    def read(self, image):
        self.images.append(image)
        return self._read(image)


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(ocr, "get_ocr_engine", lambda name: fake)
    return fake


ONE_SCALE = OcrConfig(zoom_scale=1.0, extra_scales=[])


def _moving_rider_frames(n=6, cls=PERSON, bib=42, missing=()):
    """The rider moves 100 px per frame; the bib is painted on the torso."""
    frames = []
    for i in range(n):
        image = np.zeros((700, 1200, 3), np.uint8)
        x = 150 + 100 * i
        image[460:500, x - 10:x + 10, 0] = bib
        dets = [] if i in missing else [person(1, x) if cls == PERSON else bike(1, x)]
        frames.append(_frame(i, image, dets))
    return frames


class TestExtractBib:
    def test_crop_follows_the_rider(self, engine):
        # Old code cropped every frame at the crossing position: one reading, five empty crops
        frames = _moving_rider_frames()
        ocr.extract_bib(frames, frames[-1].detections[0], OcrConfig(
            zoom_scale=1.0, extra_scales=[], confidence_threshold=1.0), crossing_frame_index=5)
        assert len(engine.images) == 6
        assert all(image[..., 0].max() == 42 for image in engine.images)

    def test_gap_is_interpolated_and_unseen_frames_are_skipped(self, engine):
        frames = _moving_rider_frames(missing=(0, 3))
        ocr.extract_bib(frames, frames[-1].detections[0], OcrConfig(
            zoom_scale=1.0, extra_scales=[], confidence_threshold=1.0), crossing_frame_index=5)
        assert len(engine.images) == 5
        assert all(image[..., 0].max() == 42 for image in engine.images)

    def test_bicycle_alone_reads_above_the_bike(self, engine):
        frames = _moving_rider_frames(cls=BIKE)
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, crossing_frame_index=5)
        assert result.bib == "42"

    def test_bicycle_uses_its_riders_box(self, engine):
        frames = _moving_rider_frames()
        for f in frames:
            p = f.detections[0]
            f.detections.append(bike(2, (p.x1 + p.x2) / 2))
        result = ocr.extract_bib(
            frames, frames[-1].detections[1], ONE_SCALE, crossing_frame_index=5, partner_id=1)
        assert result.bib == "42"
        assert engine.images[0].shape[1] == 70  # as wide as the person, not the bicycle

    def test_reading_zone_is_limited_to_the_rider(self, engine):
        frames = _moving_rider_frames()
        for f in frames:
            f.image[460:500, 1100:1120, 0] = 99  # somebody else in the same zone
        zone = [[300, 440], [1190, 440], [1190, 520], [300, 520]]
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, zone, 5)
        assert result.candidates == [{"bib": "42", "score": pytest.approx(2.7)}]

    def test_reading_zone_away_from_the_rider_is_used_as_is(self, engine):
        frames = _moving_rider_frames()
        for f in frames:
            f.image[20:40, 20:40, 0] = 77
        zone = [[0, 0], [60, 0], [60, 60], [0, 60]]
        assert ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, zone, 5).bib == "77"

    def test_early_exit_needs_several_frames_to_agree(self, engine):
        # The first frame is misread with high confidence
        texts = iter([("9", 0.99)] + [("42", 0.9)] * 7)
        engine._read = lambda image: [next(texts)]
        frames = _moving_rider_frames(8)
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, crossing_frame_index=5)
        assert result.bib == "42"
        assert 4 <= len(engine.images) < 8

    def test_rider_cut_off_by_the_picture_is_read_last(self, engine):
        # While riding into the picture only the 8 of 88 is visible
        frames = _moving_rider_frames(8, bib=88)
        for i, x in enumerate((20, 26, 30)):
            frames[i].image[..., 0] = 0
            frames[i].image[460:500, 10:x, 0] = 8
            frames[i].detections = [Detection(1, 0, 420, x + 20, 575, 0.9, PERSON)]
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, crossing_frame_index=7)
        assert result.candidates == [{"bib": "88", "score": pytest.approx(2.7)}]

    def test_crop_of_the_winning_bib_is_returned(self, engine):
        frames = _moving_rider_frames()
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, crossing_frame_index=5)
        assert result.crop[..., 0].max() == 42

    def test_without_a_number_the_rider_is_still_shown(self, engine):
        engine._read = lambda image: []
        frames = _moving_rider_frames()
        result = ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, crossing_frame_index=5)
        assert result.bib is None and result.crop.size > 0 and result.error is None

    def test_failing_engine_is_reported_once(self, engine, caplog):
        def broken(image):
            raise ValueError("bad model")
        engine._read = broken
        frames = _moving_rider_frames()
        result = ocr.extract_bib(frames, frames[-1].detections[0], OcrConfig(), crossing_frame_index=5)
        assert result.error == "bad model"
        assert sum("OCR error" in r.message for r in caplog.records) == 1

    def test_should_stop(self, engine):
        frames = _moving_rider_frames()
        ocr.extract_bib(frames, frames[-1].detections[0], ONE_SCALE, should_stop=lambda: True)
        assert engine.images == []

    def read(self, engine, texts, cfg=ONE_SCALE, **kwargs):
        """The result when the frames read as *texts*, one after the other."""
        texts = iter(texts)
        engine._read = lambda image: [(t, 0.95) for t in next(texts, ())]
        frames = _moving_rider_frames()
        return ocr.extract_bib(frames, frames[-1].detections[0], cfg, **kwargs)

    @staticmethod
    def approved(result):
        return result.corroborated and not result.ambiguous

    @pytest.mark.parametrize("text,suggestion", [
        ("1234", "1234"), ("B12", "12"), ("G7", "7"), ("12 34", "12"), ("4O", "40"),
    ])
    def test_a_guess_is_never_approved_however_often_it_is_read(self, engine, text, suggestion):
        result = self.read(engine, [[text]] * 6)
        assert result.bib == suggestion and not self.approved(result)
        assert result.candidates[0]["bib"] == suggestion

    def test_class_letter_does_not_spoil_the_clean_readings(self, engine):
        result = self.read(engine, [["12"], ["B12"], ["12"], ["12"]])
        assert result.bib == "12" and self.approved(result)

    @pytest.mark.parametrize("texts,bib", [
        ([["123"], ["1234"], ["123"], ["1234"], ["123"], []], "123"),
        ([["123"], ["1234"], ["1234"], ["1234"], ["123"], ["1234"]], "1234"),
    ])
    def test_part_of_a_number_that_is_too_long(self, engine, texts, bib):
        result = self.read(engine, texts)
        assert result.bib == bib and not self.approved(result)
        assert {c["bib"] for c in result.candidates} == {"123", "1234"}

    @pytest.mark.parametrize("read_before_stop,approved", [(1, False), (2, True)])
    def test_interrupted_after_a_few_frames(self, engine, read_before_stop, approved):
        result = self.read(engine, [["42"]] * 6, should_stop=lambda: len(engine.images) >= read_before_stop)
        assert result.bib == "42" and self.approved(result) is approved

    def test_time_limit(self, engine, monkeypatch):
        clock = iter(range(0, 1000, 2))
        monkeypatch.setattr(ocr.time, "monotonic", lambda: next(clock))
        cfg = ONE_SCALE.model_copy(update={"max_seconds_per_rider": 5})
        self.read(engine, [[]] * 6, cfg)
        assert len(engine.images) == 2

    def test_views_do_not_keep_the_frames(self):
        frames = _moving_rider_frames()
        views = ocr.bib_views(frames, frames[-1].detections[0])
        assert all(crop.base is None for _, crop in views.crops)
        assert views.nbytes < 0.1 * sum(f.image.nbytes for f in frames)

    def test_earlier_ids_of_the_rider_are_followed(self, engine):
        frames = _moving_rider_frames()
        for f in frames[:4]:
            f.detections = [person(9, 150 + 100 * f.index)]
        views = ocr.bib_views(frames, frames[-1].detections[0], other_ids=(9,))
        assert sorted(index for index, _ in views.crops) == list(range(6))


@pytest.fixture
def no_engines(monkeypatch):
    monkeypatch.setattr(ocr, "_ocr_engine", None)
    for name in ("easyocr", "paddleocr", "pytesseract"):
        monkeypatch.setitem(sys.modules, name, None)  # makes `import name` fail
    return monkeypatch


class TestOcrEngine:
    def test_nothing_installed_fails_once(self, no_engines, caplog):
        engine = ocr.get_ocr_engine("easyocr")
        for _ in range(5):
            with pytest.raises(ocr.OcrUnavailableError, match="easyocr: not installed"):
                engine.read(np.zeros((5, 5, 3), np.uint8))
        assert len(caplog.records) == 1

    def test_fallback_is_kept(self, no_engines):
        started = []

        class Reader:
            def __init__(self, *a, **k):
                started.append(1)

            def readtext(self, image):
                return [(None, "12", 0.8)]

        no_engines.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=Reader))
        for _ in range(3):
            engine = ocr.get_ocr_engine("paddleocr")
            assert engine.read(np.zeros((5, 5, 3), np.uint8)) == [("12", 0.8)]
        assert engine.active == "easyocr"
        assert started == [1]

    def test_failed_model_download_falls_through(self, no_engines):
        def reader(*a, **k):
            raise OSError("no internet")
        no_engines.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=reader))
        with pytest.raises(ocr.OcrUnavailableError, match="no internet"):
            ocr.get_ocr_engine("easyocr").ensure_ready()

    def test_tesseract_program_missing(self, no_engines):
        def version():
            raise OSError("tesseract is not in your PATH")
        no_engines.setitem(sys.modules, "pytesseract", types.SimpleNamespace(get_tesseract_version=version))
        with pytest.raises(ocr.OcrUnavailableError, match="not in your PATH"):
            ocr.get_ocr_engine("tesseract").ensure_ready()

    def test_paddle_2(self, no_engines):
        class PaddleOCR:
            def __init__(self, use_angle_cls, lang, show_log):
                pass

            def ocr(self, image, cls):
                return [[[[[0, 0]], ("42", 0.91)], [[[0, 0]], ("7", 0.5)]]]

        no_engines.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
        engine = ocr.get_ocr_engine("paddleocr")
        assert engine.read(np.zeros((5, 5, 3), np.uint8)) == [("42", 0.91), ("7", 0.5)]
        engine._engine.ocr = lambda image, cls: [None]  # 2.x's "nothing found"
        assert engine.read(np.zeros((5, 5, 3), np.uint8)) == []

    def test_paddle_3(self, no_engines):
        class PaddleOCR:
            def __init__(self, **kwargs):
                if "show_log" in kwargs or "use_angle_cls" in kwargs:
                    raise ValueError("Unknown argument: show_log")

            def predict(self, image):
                return [{"rec_texts": ["42", "7"], "rec_scores": [0.91, 0.5]}]

            def ocr(self, image):
                raise AssertionError("deprecated")

        no_engines.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
        engine = ocr.get_ocr_engine("paddleocr")
        assert engine.read(np.zeros((5, 5, 3), np.uint8)) == [("42", 0.91), ("7", 0.5)]


# ═══════════════════════════════════════════════════════════════════
# Ingest
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """2 s, 320x180 (not 1920x1080), 25 fps: left half red, right half blue."""
    path = str(tmp_path_factory.mktemp("clip") / "clip.mp4")
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=red:s=160x180:r=25:d=2",
        "-f", "lavfi", "-i", "color=blue:s=160x180:r=25:d=2",
        "-filter_complex", "hstack", "-pix_fmt", "yuv420p", path,
    ], check=True)
    return path


class TestFileSource:
    def test_reads_all_frames(self, clip):
        source = FileSource(clip)
        frames = list(source.frames())
        assert source.total_frames == len(frames) == 50
        assert [f.timestamp_ms for f in frames] == pytest.approx([40.0 * i for i in range(50)], abs=1)
        source.release()

    @pytest.mark.parametrize("positions,expected", [
        ([0, 0, 0, 0], [0, 40, 80, 120]),
        ([0, 40, 20, 120], [0, 40, 80, 120]),
        ([float("nan")] * 3, [0, 40, 80]),
    ])
    def test_bad_timestamps(self, clip, positions, expected):
        source = FileSource(clip)

        class Cap:
            left = list(positions)

            def isOpened(self):
                return True

            def read(self):
                return (True, np.zeros((2, 2, 3), np.uint8)) if self.left else (False, None)

            def get(self, prop):
                assert prop == cv2.CAP_PROP_POS_MSEC
                return self.left.pop(0)

        source._cap = Cap()
        assert [f.timestamp_ms for f in source.frames()] == pytest.approx(expected)


class TestDuration:
    @staticmethod
    def seconds(path):
        source = FileSource(str(path))
        frames = list(source.frames())
        source.release()
        return source.duration_ms / 1000, (frames[-1].timestamp_ms - frames[0].timestamp_ms) / 1000

    @pytest.mark.parametrize("name,args", [
        ("vfr.mp4", ["-vf", "select='if(lt(t,2),1,not(mod(n,6)))'", "-fps_mode", "vfr"]),
        ("vfr.mkv", ["-vf", "select='if(lt(t,2),not(mod(n,6)),1)'", "-fps_mode", "vfr"]),
        ("late.mp4", ["-output_ts_offset", "5"]),
        ("long_sound.mp4", ["-f", "lavfi", "-i", "sine=d=9", "-map", "0:v", "-map", "1:a"]),
    ])
    def test_complete_files(self, tmp_path, name, args):
        path = tmp_path / name
        inputs = ["-f", "lavfi", "-i", "testsrc2=s=64x48:r=30:d=4"]
        subprocess.run(["ffmpeg", "-v", "error", *inputs, *args, str(path)], check=True)
        claimed, read = self.seconds(path)
        assert claimed - read < 0.4

    def test_cut_off_file(self, tmp_path):
        path = tmp_path / "cut.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=10",
                        "-movflags", "+faststart", str(path)], check=True)
        path.write_bytes(path.read_bytes()[:int(path.stat().st_size * 0.7)])
        claimed, read = self.seconds(path)
        assert claimed == pytest.approx(10, abs=0.1) and claimed - read > 1


class TestRtmpSource:
    def test_uses_the_streams_own_format(self, clip):
        # Old code scaled everything to 1920x1080 at 30 fps, away from the calibration
        source = RtmpSource(clip)
        frames = list(source.frames())
        source.release()
        assert (source.width, source.height, source.fps) == (320, 180, 25.0)
        assert len(frames) == 50
        assert frames[0].image.shape == (180, 320, 3)
        assert frames[10].timestamp_ms == pytest.approx(400.0)
        assert frames[0].image[90, 40, 2] > 200 and frames[0].image[90, 280, 0] > 200
        assert frames[0].image.flags.writeable
        assert source.total_frames is None

    def test_options_win(self, clip):
        source = RtmpSource(clip, width=160, fps=5)
        frames = list(source.frames())
        source.release()
        assert frames[0].image.shape == (90, 160, 3)  # height follows the stream's shape
        assert len(frames) == pytest.approx(10, abs=1)

    def test_configured_size_when_probing_fails(self, clip, monkeypatch):
        source = RtmpSource(clip, defaults=RtmpConfig(width=64, height=48, fps=10))
        monkeypatch.setattr(source, "_probe", dict)
        assert next(source.frames()).image.shape == (48, 64, 3)
        source.release()

    def test_failure_is_an_error_with_ffmpegs_reason(self, tmp_path):
        source = RtmpSource(str(tmp_path / "missing.mp4"), width=64, height=48, fps=10)
        with pytest.raises(RuntimeError, match="No such file"):
            list(source.frames())
        source.release()

    def test_ffmpeg_not_installed(self, monkeypatch):
        monkeypatch.setenv("PATH", "")
        with pytest.raises(RuntimeError, match="not installed"):
            list(RtmpSource("rtmp://x/y").frames())

    def test_chatty_ffmpeg_does_not_block(self, tmp_path, monkeypatch):
        # More on stderr than a pipe holds (64 KB) before the first frame
        fake = tmp_path / "ffmpeg"
        fake.write_text(
            f"#!{sys.executable}\nimport sys\n"
            "sys.stderr.write('some warning\\n' * 20000)\nsys.stderr.flush()\n"
            "sys.stdout.buffer.write(bytes(4 * 2 * 3))\n"
        )
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        source = RtmpSource("rtmp://x/y", width=4, height=2, fps=30)
        done = []
        t = threading.Thread(target=lambda: done.append(list(source.frames())), daemon=True)
        t.start()
        t.join(10)
        source.interrupt()
        assert done and len(done[0]) == 1

    def test_interrupt_unblocks_a_silent_stream(self, tmp_path, monkeypatch):
        fake = tmp_path / "ffmpeg"
        fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        source = RtmpSource("rtmp://x/y", width=4, height=2, fps=30)
        done = []
        t = threading.Thread(target=lambda: done.append(list(source.frames())), daemon=True)
        t.start()
        time.sleep(0.3)
        source.interrupt()
        t.join(5)
        assert done == [[]]
        source.release()

    @pytest.fixture
    def camera(self, tmp_path, monkeypatch):
        """A stand-in for ffmpeg: 100 frames/s in real time, frame i filled with i."""
        def start(n=60, history=0, then_silent=False):
            fake = tmp_path / "ffmpeg"
            fake.write_text(
                f"#!{sys.executable}\nimport sys, time\nstart = time.monotonic()\n"
                f"for i in range({n}):\n"
                f"    time.sleep(max(0, start + (i - {history}) / 100 - time.monotonic()))\n"
                "    sys.stdout.buffer.write(bytes([i % 256]) * 24)\n    sys.stdout.flush()\n"
                f"time.sleep({60 if then_silent else 0})\n"
            )
            fake.chmod(0o755)
            monkeypatch.setenv("PATH", str(tmp_path))
            return RtmpSource("rtmp://x/y", width=4, height=2, fps=100)
        return start

    @pytest.mark.parametrize("history", [0, 100])
    def test_lag(self, camera, history):
        # A server starts with a second of the past: being that far behind counts as well
        source = camera(n=history + 60, history=history)
        lags = []
        for frame in source.frames():
            if frame.index == history:
                time.sleep(0.4)
            lags.append(source.lag_s)
        source.release()
        assert max(lags) == pytest.approx(0.4, abs=0.15)
        assert lags[-1] < 0.1

    def test_stop_delivers_what_has_been_received(self, camera):
        source = camera(n=1000)
        seen = []
        started = time.monotonic()
        for frame in source.frames():
            seen.append(frame.index)
            if frame.index == 0:
                started = time.monotonic()
                time.sleep(0.5)
                source.finish_received()
        source.release()
        assert seen == list(range(len(seen)))
        assert 45 <= len(seen) <= 75
        assert time.monotonic() - started < 2

    def test_stop_when_up_to_date_ends_at_once(self, camera, monkeypatch):
        source = camera(n=1000)
        for frame in source.frames():
            if frame.index == 20:
                time.sleep(0)
                while source._backlog:
                    source._next_frame()
                source.finish_received()
                started = time.monotonic()
        assert time.monotonic() - started < 0.5
        source.release()

    def test_stop_does_not_wait_for_a_stream_that_went_silent(self, camera, monkeypatch):
        monkeypatch.setattr(ingest, "_DRAIN_SILENCE_S", 0.2)
        source = camera(n=20, then_silent=True)
        count = 0
        for frame in source.frames():
            count += 1
            if frame.index == 0:
                time.sleep(0.5)
                source.finish_received()
        source.release()
        assert count == 20

    def test_backlog_is_limited_and_loses_nothing(self, camera, monkeypatch):
        monkeypatch.setattr(ingest, "_MAX_BACKLOG_BYTES", 5 * 24)
        source = camera(n=40)
        values, longest = [], 0
        for frame in source.frames():
            time.sleep(0.015)
            values.append(int(frame.image[0, 0, 0]))
            longest = max(longest, len(source._backlog))
        source.release()
        assert values == list(range(40)) and longest == 5

    def test_finished_video_behind_a_url_is_not_late(self, camera, monkeypatch):
        monkeypatch.setattr(ingest, "_MAX_HEAD_START_S", 0.3)
        source = camera(n=100, history=100)
        frames = source.frames()
        next(frames)
        time.sleep(0.5)
        next(frames)
        assert source._backlog and source.lag_s == 0
        source.finish_received()
        assert list(frames) == []
        source.release()

    def test_interrupt_before_start(self, clip):
        source = RtmpSource(clip)
        source.interrupt()
        assert list(source.frames()) == []


# ═══════════════════════════════════════════════════════════════════
# Detection (ultralytics replaced by a stub)
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def detection(monkeypatch):
    class YOLO:
        def __init__(self, model):
            self.calls = []

        def to(self, device):
            pass

        def track(self, frame, **kwargs):
            self.calls.append(kwargs)
            return []

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.delitem(sys.modules, "app.core.detection", raising=False)
    import app.core.detection as module
    yield module
    sys.modules.pop("app.core.detection", None)


class TestDetector:
    def test_tracker_file(self, detection):
        det = detection.Detector(AppConfig())
        with open(det._tracker_cfg) as f:
            params = yaml.safe_load(f)
        assert params["fuse_score"] is True
        det.close()
        assert not os.path.exists(det._tracker_cfg)

    def test_botsort_has_its_own_keys(self, detection):
        det = detection.Detector(AppConfig(tracker={"type": "botsort"}))
        with open(det._tracker_cfg) as f:
            params = yaml.safe_load(f)
        assert {"gmc_method", "proximity_thresh", "appearance_thresh", "with_reid", "model"} <= params.keys()
        det.close()

    @pytest.mark.parametrize("fps,frames", [(30, 30), (60, 60), (120, 120), (15, 15), (0, 5)])
    def test_track_buffer_is_a_time(self, detection, fps, frames):
        det = detection.Detector(AppConfig(), fps)
        with open(det._tracker_cfg) as f:
            assert yaml.safe_load(f)["track_buffer"] == frames
        det.close()

    @pytest.mark.parametrize("bottom,roi_bottom,kept", [
        (200, 200, True), (200, 199, True), (152, 150, True), (190, 150, False), (100, 200, True),
    ])
    def test_wheels_on_the_edge_of_the_roi(self, detection, bottom, roi_bottom, kept):
        # A box cut off by the picture ends exactly on the edge of a full-frame ROI
        class Box:
            xyxy = np.array([[40.0, 20.0, 80.0, bottom]])
            id, conf, cls = np.array([1]), np.array([0.9]), np.array([0])
        det = detection.Detector(AppConfig())
        det._model.track = lambda *a, **k: [types.SimpleNamespace(boxes=[Box()])]
        roi = [[0, 0], [300, 0], [300, roi_bottom], [0, roi_bottom]]
        assert len(det.detect_and_track(np.zeros((200, 300, 3), np.uint8), roi)) == kept
        det.close()

    def test_picture_size_is_configurable(self, detection):
        cfg = AppConfig(yolo={"imgsz": 1280, "live_imgsz": 320})
        for live, size in ((False, 1280), (True, 320)):
            det = detection.Detector(cfg, live=live)
            det.detect_and_track(np.zeros((20, 20, 3), np.uint8))
            assert det._model.calls[0]["imgsz"] == size
            det.close()

    def test_roi_mask_is_computed_once(self, detection, monkeypatch):
        calls = []
        original = detection.polygon_mask
        monkeypatch.setattr(detection, "polygon_mask", lambda *a: calls.append(1) or original(*a))
        det = detection.Detector(AppConfig())
        roi = [[0, 0], [10, 0], [10, 10]]
        for _ in range(3):
            det.detect_and_track(np.zeros((20, 20, 3), np.uint8), roi)
        assert len(calls) == 1
        det.detect_and_track(np.zeros((30, 20, 3), np.uint8), roi)
        assert len(calls) == 2
        det.close()

    def test_every_accepted_detection_can_start_a_track(self, detection):
        # yolo.confidence 0.40 used to be undone by a tracker that needed 0.60
        cfg = AppConfig()
        det = detection.Detector(cfg)
        with open(det._tracker_cfg) as f:
            params = yaml.safe_load(f)
        assert params["new_track_thresh"] == cfg.yolo.confidence >= params["track_high_thresh"]
        det.detect_and_track(np.zeros((20, 20, 3), np.uint8))
        assert det._model.calls[0]["conf"] == params["track_low_thresh"]
        det.close()
