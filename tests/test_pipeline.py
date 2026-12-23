"""The whole pipeline with a fake detector and a fake OCR engine: fast, no ML."""

from __future__ import annotations

import os
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from app.config import AppConfig
from app.core import ingest, ocr, pipeline, recorder
from app.core.ingest import Frame, FrameSource
from app.core.pipeline import _CameraMovementDetector, get_pipeline, start_pipeline, stop_pipeline
from app.core.types import Detection
from app.models import init_db, make_engine
from app.models.ranking import ranked_arrivals
from app.models.tables import Arrival, BibFeedback, Race

W, H, LINE = 400, 200, 200
FPS = 30.0


# ── Fakes ──────────────────────────────────────────────────────────

class Script(FrameSource):
    """A made-up video.  *riders* maps track id → x position per frame (None = not visible).

    Each rider's bib is painted on them: the blue channel holds the number (10 × id).
    """

    width, height, fps = W, H, FPS

    def __init__(self, riders, n=40, live=False, fail_at=None, block_at=None):
        self.riders, self.n, self.live = riders, n, live
        self.fail_at, self.block_at = fail_at, block_at
        self.unblock = threading.Event()
        self.released = False

    @property
    def total_frames(self):
        return None if self.live else self.n

    @property
    def is_live(self):
        return self.live

    def detections(self, i):
        out = []
        for tid, position in self.riders.items():
            x = position(i)
            if x is not None:
                out.append(Detection(tid, x - 15, 60, x + 15, 160, 0.9, 0))
        return out

    def frames(self):
        for i in range(self.n):
            if i == self.fail_at:
                raise RuntimeError("ffmpeg stopped with exit code 1: Connection reset")
            if i == self.block_at:
                self.unblock.wait(20)
                return
            image = np.zeros((H, W, 3), np.uint8)
            for d in self.detections(i):
                image[80:120, max(0, int(d.x1)):max(0, int(d.x2)), 0] = 10 * d.track_id
            yield Frame(image, i * 1000 / FPS, i)

    def interrupt(self):
        self.unblock.set()

    def release(self):
        self.released = True


def moving(start, speed=10):
    return lambda i: start + speed * i


class FakeEngine:
    def __init__(self):
        self.read_bib = lambda image: [(str(int(image[..., 0].max())), 0.9)]
        self.ready_error = None

    def ensure_ready(self):
        if self.ready_error:
            raise ocr.OcrUnavailableError(self.ready_error)
        return "fake"

    def read(self, image):
        return self.read_bib(image)


class World:
    """One race with everything around the pipeline replaced."""

    def __init__(self, tmp_path, monkeypatch):
        self.monkeypatch = monkeypatch
        self.cfg = AppConfig(
            burst={"frames_before": 8, "frames_after": 2},
            ocr={"zoom_scale": 1.0, "extra_scales": []},
            output={"base_dir": str(tmp_path / "out")},
        )
        engine = make_engine(f"sqlite:///{tmp_path}/p.db")
        init_db(engine)
        self.factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
        self.race_id = self.add_race()
        self.engine = FakeEngine()
        self.messages = []
        self.source = None
        self.source_args = None

        world = self

        class Detector:
            def __init__(self, cfg):
                pass

            def detect_and_track(self, image, roi):
                world.detected = getattr(world, "detected", -1) + 1
                return world.source.detections(world.detected)

            def close(self):
                pass

        def create_source(input_type, path, **kwargs):
            world.source_args = kwargs
            return world.source

        monkeypatch.setitem(sys.modules, "app.core.detection", types.SimpleNamespace(Detector=Detector))
        monkeypatch.setattr(ingest, "create_source", create_source)
        monkeypatch.setattr(pipeline, "get_config", lambda: self.cfg)
        monkeypatch.setattr(recorder, "get_ocr_engine", lambda name: self.engine)
        monkeypatch.setattr(ocr, "get_ocr_engine", lambda name: self.engine)
        monkeypatch.setattr(recorder, "_SAVE_RETRY_S", 0.01)
        from app.api.ws import manager
        monkeypatch.setattr(manager, "broadcast_sync", lambda race, data: self.messages.append(data))

    def add_race(self, **kwargs):
        with self.factory() as db:
            race = Race(name="R", finish_line=[[LINE, 0], [LINE, H]],
                        roi_polygon=[[0, 0], [W, 0], [W, H], [0, H]], **kwargs)
            db.add(race)
            db.commit()
            return race.id

    def start(self, source, input_type="file", options=None):
        self.source = source
        self.detected = -1
        return start_pipeline(self.race_id, self.factory, input_type, "x", options)

    def run(self, source, **kwargs):
        pipe = self.start(source, **kwargs)
        assert pipe.join(20)
        return pipe.status

    def arrivals(self):
        """In finishing order."""
        with self.factory() as db:
            return ranked_arrivals(db, self.race_id)

    def sent(self, kind):
        return [m for m in self.messages if m["type"] == kind]


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    yield w
    if w.source is not None:
        w.source.interrupt()
    stop_pipeline(w.race_id, wait=10)
    pipeline.remove_pipeline(w.race_id)


def wait_until(condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


# ── Whole runs ─────────────────────────────────────────────────────

def test_riders_are_timed_read_and_stored(world):
    status = world.run(Script({1: moving(0), 2: moving(-35), 3: moving(-95)}))
    assert status.as_dict() == {
        "state": "finished", "frames_processed": 40, "total_frames": 40,
        "arrivals_detected": 3, "error": None, "camera_moved": False,
    }
    rows = world.arrivals()
    assert [(r.track_id, r.bib, r.auto_position, r.status) for r in rows] == [
        (1, "10", 1, "AUTO_OK"), (2, "20", 2, "AUTO_OK"), (3, "30", 3, "AUTO_OK"),
    ]
    assert rows[1].timestamp_ms - rows[0].timestamp_ms == pytest.approx(3.5 * 1000 / FPS)
    assert all(r.manual_position is None for r in rows)
    first = rows[0]
    assert first.bbox[2] - first.bbox[0] == 30
    assert cv2.imread(first.crossing_frame_path).shape == (H, W, 3)
    assert cv2.imread(first.bib_crop_path)[..., 0].max() > 5
    assert os.path.dirname(first.bib_crop_path) == first.burst_dir
    assert len([f for f in os.listdir(first.burst_dir) if f.startswith("frame_")]) == 11
    assert world.source.released


def test_messages(world):
    world.run(Script({1: moving(0)}))
    statuses = world.sent("status")
    assert [statuses[0]["state"], statuses[-1]["state"]] == ["running", "finished"]
    assert statuses[-1]["total_frames"] == 40
    message, = world.sent("arrival")
    assert message["arrival"]["bib"] == message["bib"] == "10"
    assert message["position"] == message["arrival"]["effective_position"] == 1
    assert message["arrival"]["has_crop"] is True
    assert message.keys() >= {"id", "confidence", "timestamp_ms", "status"}


def test_progress_is_sent_while_running_but_throttled(world, monkeypatch):
    monkeypatch.setattr(pipeline, "_STATUS_INTERVAL_S", 0.05)

    class Slow(Script):
        def frames(self):
            for f in super().frames():
                time.sleep(0.005)
                yield f

    world.run(Slow({}))
    progress = [m["frames_processed"] for m in world.sent("status") if m["state"] == "running"]
    assert 3 <= len(progress) <= 10
    assert progress == sorted(progress)


def test_real_video_file(world, tmp_path, monkeypatch):
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(40):
        image = np.full((H, W, 3), 90, np.uint8)
        x = 10 * i
        cv2.rectangle(image, (x - 15, 60), (x + 15, 160), (0, 255, 0), -1)
        writer.write(image)
    writer.release()

    class GreenDetector:
        def __init__(self, cfg):
            pass

        def detect_and_track(self, image, roi):
            ys, xs = np.nonzero((image[..., 1] > 200) & (image[..., 0] < 60))
            if len(xs) < 50:
                return []
            return [Detection(1, xs.min(), ys.min(), xs.max(), ys.max(), 0.9, 0)]

        def close(self):
            pass

    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "app.core.detection", types.SimpleNamespace(Detector=GreenDetector))
    monkeypatch.setattr(pipeline, "get_config", lambda: world.cfg)
    engine = FakeEngine()
    engine.read_bib = lambda image: [("7", 0.9)]
    monkeypatch.setattr(recorder, "get_ocr_engine", lambda name: engine)
    monkeypatch.setattr(ocr, "get_ocr_engine", lambda name: engine)
    pipe = start_pipeline(world.race_id, world.factory, "file", path)
    assert pipe.join(20) and pipe.status.state == "finished"
    row, = world.arrivals()
    assert row.bib == "7"
    assert row.timestamp_ms == pytest.approx(20 * 1000 / FPS, abs=10)


# ── Order ──────────────────────────────────────────────────────────

def test_order_does_not_depend_on_ocr_speed(world):
    def slow_for_the_winner(image):
        bib = int(image[..., 0].max())
        time.sleep(0.05 if bib == 10 else 0)
        return [(str(bib), 0.9)]
    world.engine.read_bib = slow_for_the_winner
    world.run(Script({1: moving(0), 2: moving(-15), 3: moving(-25)}))
    assert [(r.track_id, r.auto_position) for r in world.arrivals()] == [(1, 1), (2, 2), (3, 3)]


def test_same_frame_is_ordered_by_crossing_time(world):
    # Both cross between frames 19 and 20; 8 is a little ahead but listed after 3
    world.run(Script({3: moving(1), 8: moving(8)}))
    assert [r.track_id for r in world.arrivals()] == [8, 3]


def test_rider_hidden_while_crossing_gets_the_place_of_their_time(world):
    # 1 crosses at frame 19.5 but isn't seen from frame 15 to 26; 2 crosses at 22, 3 at 23
    world.run(Script({
        1: lambda i: None if 15 <= i <= 26 else 5 + 10 * i,
        2: moving(-20), 3: moving(-30),
    }))
    assert [(r.track_id, r.auto_position) for r in world.arrivals()] == [(1, 1), (2, 2), (3, 3)]


def test_second_run_continues_after_the_highest_position(world):
    world.run(Script({1: moving(0), 2: moving(-30), 3: moving(-60)}))
    with world.factory() as db:  # count()+1 would now hand out position 3 again
        db.delete(db.query(Arrival).filter_by(track_id=1).one())
        db.commit()
    world.run(Script({1: moving(0)}))
    rows = world.arrivals()
    assert [(r.track_id, r.auto_position) for r in rows] == [(2, 2), (3, 3), (1, 4)]
    assert len({r.burst_dir for r in rows}) == 3


def test_second_run_keeps_the_first_runs_pictures(world):
    world.run(Script({1: moving(0)}))
    world.run(Script({1: moving(0)}))
    first, second = world.arrivals()
    assert first.burst_dir != second.burst_dir


# ── An arrival is never lost ───────────────────────────────────────

def check_unread(world, status, n=1):
    assert status.state == "finished"
    rows = world.arrivals()
    assert [(r.bib, r.status) for r in rows] == [(None, "NEEDS_REVIEW")] * n
    return rows


def test_ocr_crash(world):
    def crash(image):
        raise ValueError("model exploded")
    world.engine.read_bib = crash
    status = world.run(Script({1: moving(0), 2: moving(-40)}))
    check_unread(world, status, 2)
    assert "model exploded" in status.error


def test_no_ocr_engine(world):
    world.engine.ready_error = "No OCR engine available"
    status = world.run(Script({1: moving(0), 2: moving(-40)}))
    rows = check_unread(world, status, 2)
    assert "No OCR engine available" in status.error
    assert rows[0].crossing_frame_path
    assert sum(m["error"] is not None for m in world.sent("status")) >= 1


def test_burst_cannot_be_written(world, monkeypatch):
    def full(*args):
        raise OSError("No space left on device")
    monkeypatch.setattr(recorder, "save_burst", full)
    status = world.run(Script({1: moving(0)}))
    row, = world.arrivals()
    assert (row.bib, row.crossing_frame_path) == ("10", None)
    assert "No space left" in status.error


def test_database_hiccup_is_retried(world, monkeypatch):
    original, failures = recorder.next_auto_position, []

    def flaky(db, race_id):
        if len(failures) < 1:
            failures.append(1)
            raise RuntimeError("database is locked")
        return original(db, race_id)
    monkeypatch.setattr(recorder, "next_auto_position", flaky)
    world.run(Script({1: moving(0)}))
    assert [r.bib for r in world.arrivals()] == ["10"]


def test_rejected_details_still_leave_an_arrival(world, monkeypatch):
    monkeypatch.setattr(recorder.ArrivalRecorder, "_gallery_confidence", lambda *a: "not a number")
    status = world.run(Script({1: moving(0)}))
    check_unread(world, status)


def test_unsaveable_arrival_is_reported_and_the_run_goes_on(world, monkeypatch):
    original = recorder.ArrivalRecorder._insert

    def insert(self, db, event, fields):
        if event.track_id == 1:
            raise RuntimeError("boom")
        return original(self, db, event, fields)
    monkeypatch.setattr(recorder.ArrivalRecorder, "_insert", insert)
    status = world.run(Script({1: moving(0), 2: moving(-40)}))
    assert [r.track_id for r in world.arrivals()] == [2]
    assert "could not be saved" in status.error


def test_stream_breaks_down_after_a_finish(world):
    status = world.run(Script({1: moving(0)}, live=True, fail_at=22), input_type="rtmp")
    assert status.state == "error" and "Connection reset" in status.error
    assert [r.track_id for r in world.arrivals()] == [1]
    assert world.sent("error") == [{"type": "error", "message": status.error}]
    assert world.sent("status")[-1]["state"] == "error"


def test_one_uncorroborated_reading_needs_review(world):
    readings = iter([[("42", 0.99)]])
    world.engine.read_bib = lambda image: next(readings, [])
    world.run(Script({1: moving(0)}))
    row, = world.arrivals()
    assert (row.bib, row.status) == ("42", "NEEDS_REVIEW")


def test_near_tie_is_never_approved(world):
    # The confidence threshold alone must not decide: here it lets everything through
    world.cfg.ocr.confidence_threshold = 0.1
    readings = iter([[("8", 0.962)], [("88", 0.96)]] * 20)
    world.engine.read_bib = lambda image: next(readings)
    world.run(Script({1: moving(0)}))
    row, = world.arrivals()
    assert (row.bib, row.status) == ("88", "NEEDS_REVIEW")
    assert row.confidence < 0.55


# ── Memory ─────────────────────────────────────────────────────────

def _long_queue(world, monkeypatch, live):
    monkeypatch.setattr(recorder, "_MAX_PENDING_BYTES", 15 * W * H * 3)
    world.engine.read_bib = lambda image: time.sleep(0.005) or [(str(int(image[..., 0].max())), 0.9)]
    largest = []
    original = recorder.ArrivalRecorder.submit

    def submit(self, event, frames):
        original(self, event, frames)
        jobs = [*self._waiting, *([self._current] if self._current else [])]
        largest.append(len({id(f) for j in jobs for f in j.frames}))
    monkeypatch.setattr(recorder.ArrivalRecorder, "submit", submit)
    riders = {tid: moving(200 - 50 * tid) for tid in range(1, 11)}
    world.run(Script(riders, n=60, live=live), input_type="rtmp" if live else "file")
    return max(largest)


def test_file_waits_for_a_slow_ocr(world, monkeypatch):
    assert _long_queue(world, monkeypatch, live=False) <= 15
    assert [r.bib for r in world.arrivals()] == [str(10 * t) for t in range(1, 11)]


def test_live_bursts_are_thinned_but_nobody_is_dropped(world, monkeypatch):
    _long_queue(world, monkeypatch, live=True)
    rows = world.arrivals()
    assert [r.bib for r in rows] == [str(10 * t) for t in range(1, 11)]
    assert all(os.path.isfile(r.crossing_frame_path) for r in rows)
    assert min(len(os.listdir(r.burst_dir)) for r in rows) < 11


# ── Gallery ────────────────────────────────────────────────────────

def test_gallery_confidence_from_the_bib_crop(world):
    from app.api.feedback import _compute_feature
    crop = np.zeros((60, 30, 3), np.uint8)
    crop[10:50, :, 0] = 10
    with world.factory() as db:
        db.add(BibFeedback(race_id=world.race_id, bib="10", feature_vector=_compute_feature(crop)))
        db.commit()
    world.run(Script({1: moving(0), 2: moving(-40)}))
    known, unknown = world.arrivals()
    assert known.gallery_confidence > 0.9
    assert unknown.gallery_confidence is None


# ── Failing starts ─────────────────────────────────────────────────

def test_missing_dependency(world, monkeypatch):
    # The import used to be outside the try: thread dead, state "running" for good
    monkeypatch.setitem(sys.modules, "app.core.detection", None)
    status = world.run(Script({}))
    assert status.state == "error"
    assert "app.core.detection" in status.error and "requirements.txt" in status.error


def test_race_without_calibration(world):
    with world.factory() as db:
        db.get(Race, world.race_id).finish_line = None
        db.commit()
    status = world.run(Script({}))
    assert status.state == "error" and "Calibration" in status.error


def test_video_without_frames(world):
    status = world.run(Script({}, n=0))
    assert status.state == "error" and "No frames" in status.error


def test_truncated_video_is_mentioned(world):
    class Truncated(Script):
        total_frames = 100
    status = world.run(Truncated({1: moving(0)}))
    assert status.state == "finished" and "40 of about 100" in status.error


# ── Start / stop ───────────────────────────────────────────────────

def test_start_is_refused_until_the_old_run_has_ended(world):
    release_ocr = threading.Event()
    world.engine.read_bib = lambda image: release_ocr.wait(10) and [("10", 0.9)]
    pipe = world.start(Script({1: moving(0)}, live=True, block_at=30), input_type="rtmp")
    wait_until(lambda: pipe.status.frames_processed == 30)
    with pytest.raises(RuntimeError, match="already running"):
        world.start(Script({}))
    assert stop_pipeline(world.race_id) is False
    assert pipe.status.state == "stopping"
    with pytest.raises(RuntimeError, match="still stopping"):
        start_pipeline(world.race_id, world.factory, "file", "x")
    assert pipeline.remove_pipeline(world.race_id) is False
    assert get_pipeline(world.race_id) is pipe
    release_ocr.set()
    assert pipe.join(10)
    assert pipe.status.state == "finished"
    assert len(world.arrivals()) == 1
    assert world.run(Script({})).state == "finished"


def test_stop_unblocks_a_silent_stream(world):
    pipe = world.start(Script({}, live=True, block_at=5), input_type="rtmp")
    wait_until(lambda: pipe.status.frames_processed == 5)
    started = time.monotonic()
    assert stop_pipeline(world.race_id, wait=10) is True
    assert time.monotonic() - started < 3
    assert pipe.status.state == "finished"


def test_finished_only_after_the_queue_is_empty(world):
    release_ocr = threading.Event()
    world.engine.read_bib = lambda image: release_ocr.wait(10) and [("10", 0.9)]
    pipe = world.start(Script({1: moving(0)}))
    wait_until(lambda: world.source.released)
    time.sleep(0.05)
    assert pipe.status.state == "running" and world.arrivals() == []
    release_ocr.set()
    assert pipe.join(10)
    assert pipe.status.state == "finished" and len(world.arrivals()) == 1


def test_waiting_stop_stores_riders_without_reading_them(world):
    started_reading = threading.Event()

    def slow(image):
        started_reading.set()
        time.sleep(0.05)
        return []
    world.engine.read_bib = slow
    world.start(Script({t: moving(-20 * t) for t in range(1, 6)}, n=45))
    assert started_reading.wait(10)
    started = time.monotonic()
    assert stop_pipeline(world.race_id, wait=10)
    assert time.monotonic() - started < 2
    assert len(world.arrivals()) == get_pipeline(world.race_id).status.arrivals_detected >= 1


def test_concurrent_starts_give_one_run(world):
    world.source = Script({}, live=True, block_at=1)
    results = []

    def go():
        try:
            results.append(start_pipeline(world.race_id, world.factory, "rtmp", "x"))
        except RuntimeError as e:
            results.append(e)
    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(isinstance(r, pipeline.ProcessingPipeline) for r in results) == 1


def test_stop_all(world):
    pipe = world.start(Script({}, live=True, block_at=5), input_type="rtmp")
    assert pipeline.stop_all(wait=10) is True
    assert not pipe.is_active
    assert pipeline.stop_all(wait=0) is True


def test_stop_without_a_pipeline():
    assert stop_pipeline("nope") is True
    assert stop_pipeline("nope", wait=1) is True
    assert pipeline.remove_pipeline("nope") is True


def test_race_deleted_during_the_run(world):
    def delete_race(image):
        with world.factory() as db:
            race = db.get(Race, world.race_id)
            if race is not None:
                db.delete(race)
                db.commit()
        return []
    world.engine.read_bib = delete_race
    assert world.run(Script({1: moving(0)})).state == "finished"
    with world.factory() as db:
        assert db.query(Arrival).count() == 0


# ── Options ────────────────────────────────────────────────────────

def test_stream_options(world):
    world.run(Script({}, live=True), input_type="rtmp",
              options={"width": 1280, "height": None, "fps": 60, "reset": False})
    assert world.source_args == {"width": 1280, "fps": 60, "defaults": world.cfg.rtmp}


def test_options_do_not_apply_to_files(world):
    world.run(Script({}), options={"width": 1280, "fps": 60})
    assert world.source_args == {}


# ── Camera movement ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def scene():
    """1280x720 view with structure at several scales, and room around it to pan."""
    rng = np.random.default_rng(1)
    small = rng.integers(0, 255, (40, 70, 3), np.uint8)
    image = cv2.resize(small, (1400, 800), interpolation=cv2.INTER_CUBIC)
    fine = cv2.resize(rng.integers(0, 60, (200, 350, 3), np.uint8), (1400, 800))
    return cv2.add(image // 2, fine)


def _view(scene, dx=0, dy=0):
    return scene[40 + dy:760 + dy, 60 + dx:1340 + dx].copy()


def _moved(first, second, threshold=5.0):
    det = _CameraMovementDetector(1, threshold)
    assert det.check(0, first) is False
    return det.check(1, second)


@pytest.mark.parametrize("dx,dy", [(8, 0), (0, -9), (25, 14), (-50, 30)])
def test_shifted_camera_is_noticed(scene, dx, dy):
    assert _moved(_view(scene), _view(scene, dx, dy))


@pytest.mark.parametrize("dx", [0, 2])
def test_still_camera(scene, dx):
    assert not _moved(_view(scene), _view(scene, dx))


@pytest.mark.parametrize("change", [lambda v: v * 0.5, lambda v: v + 60, lambda v: v * 1.3 + 20])
def test_light_is_not_movement(scene, change):
    # The old mean-difference check called this 60 "px"
    changed = np.clip(change(_view(scene).astype(np.float32)), 0, 255).astype(np.uint8)
    assert not _moved(_view(scene), changed)


@pytest.mark.parametrize("width", [120, 300, 550])
def test_passing_rider_is_not_movement(scene, width):
    first, second = _view(scene), _view(scene)
    rider = np.random.default_rng(2).integers(0, 255, (60, width // 10, 3), np.uint8)
    rider = cv2.resize(rider, (width, 600))
    first[100:700, 100:100 + width] = rider
    second[100:700, 400:400 + width] = rider
    assert not _moved(first, second)
