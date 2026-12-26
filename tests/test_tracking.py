"""Tracker: one lasting id per rider."""

from __future__ import annotations

import numpy as np
import pytest

from app.extractors.video.tracking import Tracker, overlap

PERSON, BICYCLE = 0, 1


def box(x, y=100, w=40, h=100):
    return [x, y, x + w, y + h]


class Scene:
    def __init__(self, buffer=30):
        self.tracker = Tracker(high=0.4, low=0.1, new=0.4, buffer=buffer, match=0.8)

    def see(self, *things):
        """things: (box, score, kind); returns the id of each, None if it has none."""
        boxes = np.array([t[0] for t in things], float).reshape(-1, 4)
        scores, kinds = np.array([t[1] for t in things]), np.array([t[2] for t in things])
        ids = dict(self.tracker.update(boxes, scores, kinds))
        return [ids.get(i) for i in range(len(things))]


def test_overlap():
    result = overlap(np.array([box(0)]), np.array([box(0), box(20), box(40), box(500)]))
    assert result[0] == pytest.approx([1, 1 / 3, 0, 0])


def test_id_lasts_while_moving():
    scene = Scene()
    ids = {scene.see((box(12 * i), 0.9, PERSON))[0] for i in range(40)}
    assert len(ids) == 1


def test_weak_detection_continues_a_track_but_starts_none():
    scene = Scene()
    first = scene.see((box(0), 0.9, PERSON))
    assert scene.see((box(5), 0.2, PERSON), (box(500), 0.2, PERSON)) == [first[0], None]
    assert scene.see((box(10), 0.2, PERSON), (box(500), 0.2, PERSON)) == [first[0], None]


def test_single_false_alarm_gets_no_id():
    scene = Scene()
    scene.see()
    assert scene.see((box(0), 0.9, PERSON)) == [None]
    assert scene.see() == []
    assert scene.see((box(0), 0.9, PERSON)) == [None]
    assert scene.see((box(2), 0.9, PERSON)) != [None]


def test_hidden_rider_keeps_the_id_for_a_while():
    for hidden, same in ((8, True), (20, False)):
        scene = Scene(buffer=10)
        before = [scene.see((box(10 * i), 0.9, PERSON))[0] for i in range(20)][-1]
        for _ in range(hidden):
            scene.see()
        x = 10 * (20 + hidden)
        after = [scene.see((box(x + 10 * i), 0.9, PERSON))[0] for i in range(3)][-1]
        assert (after == before) == same


def test_rider_and_bicycle_never_swap_ids():
    scene, seen = Scene(), set()
    for i in range(20):
        # The boxes change places: only the kind tells which is which
        offset = 10 if i % 2 else 0
        ids = scene.see((box(8 * i + offset), 0.9, PERSON), (box(8 * i + 10 - offset), 0.9, BICYCLE))
        seen.add(tuple(ids))
    assert len(seen) == 1 and len(set(ids)) == 2


def test_overtaking_riders_keep_their_ids():
    scene = Scene()
    for i in range(60):
        ids = scene.see((box(8 * i, 100), 0.9, PERSON), (box(200 + 3 * i, 140), 0.9, PERSON))
        if i == 0:
            first = ids
    assert ids == first
