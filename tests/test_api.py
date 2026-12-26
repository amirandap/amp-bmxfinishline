"""FastAPI endpoint integration tests.

These run the real app on a temporary SQLite database (see conftest.py) and need no
ML dependencies: no test here starts a pipeline.
"""

from __future__ import annotations

import csv
import io
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.api import processing
from app.models import get_session_factory
from app.models.tables import Arrival, AuditLog, BibFeedback


@pytest.fixture(autouse=True)
def no_real_pipeline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test started a real pipeline")

    monkeypatch.setattr(processing, "start_pipeline", refuse)


@pytest.fixture
def race_id(client):
    return client.post("/races", json={"name": "Race"}).json()["id"]


def add_arrival(race_id: str, **values) -> str:
    """Insert a row the way the pipeline does."""
    row = {"track_id": 1, "timestamp_ms": 1000.0, "confidence": 0.9, "status": "AUTO_OK", **values}
    with get_session_factory()() as db:
        arrival = Arrival(race_id=race_id, **row)
        db.add(arrival)
        db.commit()
        return arrival.id


def listing(client, race_id: str) -> list[dict]:
    r = client.get(f"/races/{race_id}/arrivals")
    assert r.status_code == 200, r.text
    return r.json()


def audit_actions(client, race_id: str) -> list[str]:
    return [row["action"] for row in client.get(f"/races/{race_id}/audit").json()]


# ── Health ─────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


# ── Race CRUD ──────────────────────────────────────────────────────

class TestRaces:
    def test_list_empty(self, client):
        r = client.get("/races")
        assert r.status_code == 200
        assert r.json() == []

    def test_create_race(self, client):
        r = client.post("/races", json={"name": "Test Race"})
        assert r.status_code == 201
        body = r.json()
        assert body["name"] == "Test Race"
        assert "id" in body
        TestRaces._race_id = body["id"]

    def test_list_returns_created(self, client):
        r = client.get("/races")
        assert r.status_code == 200
        names = [race["name"] for race in r.json()]
        assert "Test Race" in names

    def test_get_race(self, client):
        r = client.get(f"/races/{TestRaces._race_id}")
        assert r.status_code == 200
        assert r.json()["id"] == TestRaces._race_id

    def test_get_race_not_found(self, client):
        r = client.get("/races/doesnotexist")
        assert r.status_code == 404

    def test_create_race_blank_name(self, client):
        r = client.post("/races", json={"name": ""})
        assert r.status_code == 422

    def test_delete_race(self, client):
        # Create a throwaway race to delete
        r = client.post("/races", json={"name": "DeleteMe"})
        rid = r.json()["id"]
        r = client.delete(f"/races/{rid}")
        assert r.status_code == 204
        # Confirm gone
        r = client.get(f"/races/{rid}")
        assert r.status_code == 404

    def test_delete_race_not_found(self, client):
        r = client.delete("/races/doesnotexist")
        assert r.status_code == 404


# ── Calibration ────────────────────────────────────────────────────

class TestCalibration:
    @pytest.fixture(autouse=True)
    def setup(self, client):
        r = client.post("/races", json={"name": "Calib Race"})
        self.race_id = r.json()["id"]

    VALID_CALIB = {
        "roi_polygon": [[0, 0], [1920, 0], [1920, 1080], [0, 1080]],
        "finish_line": [[960, 0], [960, 1080]],
        "reading_zone": [[400, 200], [700, 200], [700, 600], [400, 600]],
    }

    def test_get_calibration_defaults(self, client):
        """Races are created with default calibration pre-populated."""
        r = client.get(f"/races/{self.race_id}/calibration")
        assert r.status_code == 200
        body = r.json()
        # finish_line: vertical centre of the default 1280×720 frame
        assert isinstance(body["finish_line"], list) and len(body["finish_line"]) == 2
        # roi_polygon: full-frame rectangle (4 corners)
        assert isinstance(body["roi_polygon"], list) and len(body["roi_polygon"]) == 4

    def test_set_calibration(self, client):
        r = client.post(f"/races/{self.race_id}/calibration", json=self.VALID_CALIB)
        assert r.status_code == 200
        body = r.json()
        assert body["finish_line"] == [[960, 0], [960, 1080]]
        assert len(body["roi_polygon"]) == 4

    def test_calibration_invalid_finish_line(self, client):
        bad = dict(self.VALID_CALIB)
        bad["finish_line"] = [[0, 0]]  # only 1 point
        r = client.post(f"/races/{self.race_id}/calibration", json=bad)
        assert r.status_code in (400, 422)

    def test_calibration_invalid_roi(self, client):
        bad = dict(self.VALID_CALIB)
        bad["roi_polygon"] = [[0, 0], [1, 1]]  # only 2 points
        r = client.post(f"/races/{self.race_id}/calibration", json=bad)
        assert r.status_code in (400, 422)

    def test_calibration_race_not_found(self, client):
        r = client.post("/races/notexist/calibration", json=self.VALID_CALIB)
        assert r.status_code == 404


# ── Processing ─────────────────────────────────────────────────────

class TestProcessing:
    @pytest.fixture(autouse=True)
    def setup(self, client):
        r = client.post("/races", json={"name": "Process Race"})
        self.race_id = r.json()["id"]

    def test_status_idle_no_pipeline(self, client):
        r = client.get(f"/races/{self.race_id}/process/status")
        assert r.status_code == 200
        assert r.json()["state"] == "idle"

    def test_start_missing_file(self, client):
        r = client.post(f"/races/{self.race_id}/process/start", json={
            "input_type": "file", "input": "/tmp/does_not_exist.mp4"
        })
        assert r.status_code == 422
        assert client.get(f"/races/{self.race_id}").json()["video_path"] is None

    def test_stop_no_pipeline(self, client):
        r = client.post(f"/races/{self.race_id}/process/stop")
        assert r.status_code == 404


# ── Arrivals ───────────────────────────────────────────────────────

class TestArrivals:
    @pytest.fixture(autouse=True)
    def setup(self, client):
        r = client.post("/races", json={"name": "Arrival Race"})
        self.race_id = r.json()["id"]
        self.arrival_id = add_arrival(self.race_id, timestamp_ms=12345.0, bib="42", auto_position=1)

    def test_list_arrivals(self, client):
        r = client.get(f"/races/{self.race_id}/arrivals")
        assert r.status_code == 200
        items = r.json()
        assert len(items) >= 1
        assert items[0]["bib"] == "42"

    def test_list_arrivals_race_not_found(self, client):
        r = client.get("/races/notexist/arrivals")
        assert r.status_code == 404

    def test_patch_arrival_bib(self, client):
        r = client.patch(
            f"/races/{self.race_id}/arrivals/{self.arrival_id}",
            json={"bib": "99", "status": "MANUAL_OK"},
        )
        assert r.status_code == 200
        assert r.json()["bib"] == "99"
        assert r.json()["status"] == "MANUAL_OK"

    def test_patch_invalid_status(self, client):
        r = client.patch(
            f"/races/{self.race_id}/arrivals/{self.arrival_id}",
            json={"status": "INVALID_STATUS"},
        )
        assert r.status_code == 422

    def test_reorder_arrivals(self, client):
        r = client.post(
            f"/races/{self.race_id}/arrivals/reorder",
            json={"arrival_ids_in_order": [self.arrival_id]},
        )
        assert r.status_code == 200
        assert r.json()[0]["manual_position"] == 1

    def test_image_not_found(self, client):
        r = client.get(f"/races/{self.race_id}/arrivals/{self.arrival_id}/image")
        assert r.status_code == 404  # no crossing frame set

    def test_delete_arrival(self, client):
        aid = add_arrival(
            self.race_id, track_id=2, timestamp_ms=99999.0, bib="77", status="NEEDS_REVIEW", auto_position=2,
        )

        r = client.delete(f"/races/{self.race_id}/arrivals/{aid}")
        assert r.status_code == 204
        # Confirm not in list
        items = client.get(f"/races/{self.race_id}/arrivals").json()
        assert all(x["id"] != aid for x in items)

    def test_delete_arrival_not_found(self, client):
        r = client.delete(f"/races/{self.race_id}/arrivals/doesnotexist")
        assert r.status_code == 404


# ── Export ─────────────────────────────────────────────────────────

class TestExport:
    @pytest.fixture(autouse=True)
    def setup(self, client):
        r = client.post("/races", json={"name": "Export Race"})
        self.race_id = r.json()["id"]

    def test_export_csv_empty(self, client):
        r = client.get(f"/races/{self.race_id}/export.csv")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]
        lines = r.text.strip().splitlines()
        assert lines[0].startswith("position")

    def test_export_json_empty(self, client):
        r = client.get(f"/races/{self.race_id}/export.json")
        assert r.status_code == 200
        body = r.json()
        assert body["race_id"] == self.race_id
        assert body["results"] == []


# ── Auto-Detect Calibration ────────────────────────────────────────

class TestAutoDetectCalibration:
    @pytest.fixture(autouse=True)
    def setup(self, client):
        r = client.post("/races", json={"name": "AutoDetect Race"})
        self.race_id = r.json()["id"]

    def test_race_not_found(self, client):
        r = client.post("/races/notexist/calibration/auto-detect", json={
            "video_path": "videos/test.mp4"
        })
        assert r.status_code == 404

    def test_missing_video_file(self, client):
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
            "video_path": "videos/nonexistent_does_not_exist.mp4"
        })
        assert r.status_code == 422

    def test_invalid_orientation(self, client):
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
            "video_path": "videos/test.mp4",
            "orientation": "diagonal",
        })
        assert r.status_code == 422

    def test_detect_with_synthetic_frame(self, client, make_video):
        """The absolute path that /upload returns must work, and the stripe is found."""
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
            "video_path": str(make_video()),
            "frame_no": 0,
            "orientation": "horizontal",
            "angle_thresh_deg": 20.0,
            "expected_y_frac": [0.1, 0.9],
            "roi_xywh": None,
            "save": False,
        })
        assert r.status_code == 200, r.text
        (x1, y1), (x2, y2) = r.json()["finish_line"]
        assert abs(y1 - 60) <= 8 and abs(y2 - 60) <= 8
        assert abs(x2 - x1) > 200
        # save=False leaves the race alone
        saved = client.get(f"/races/{self.race_id}/calibration").json()["finish_line"]
        assert saved == [[640, 0], [640, 720]]

    def test_defaults_to_the_uploaded_video_and_saves(self, client, make_video):
        with make_video().open("rb") as f:
            client.post(f"/races/{self.race_id}/upload", files={"file": ("clip.mp4", f)})
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={"expected_y_frac": [0.1, 0.9]})
        assert r.status_code == 200, r.text
        assert client.get(f"/races/{self.race_id}").json()["finish_line"] == r.json()["finish_line"]
        assert audit_actions(client, self.race_id)[0] == "auto_detect_calibration"

    def test_no_video_at_all(self, client):
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={})
        assert r.status_code == 422

    def test_finds_vertical_line(self, client, make_video):
        video = make_video(bar="vertical", at=100)
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
            "video_path": str(video), "orientation": "vertical",
        })
        assert r.status_code == 200, r.text
        (x1, _), (x2, _) = r.json()["finish_line"]
        assert abs(x1 - 100) <= 8 and abs(x2 - 100) <= 8

    def test_samples_by_time_at_any_frame_rate(self, client, tmp_path):
        """At 60 fps, 1 s is frame 60: the bar has moved there, but not yet at frame 30."""
        import cv2
        import numpy as np

        video = tmp_path / "sixty.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60, (320, 180))
        for i in range(90):
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            top = 55 if i < 45 else 125
            frame[top:top + 10, 30:290] = 255
            writer.write(frame)
        writer.release()

        def line_y(**where):
            r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
                "video_path": str(video), "expected_y_frac": [0.1, 0.9], "save": False, **where,
            })
            assert r.status_code == 200, r.text
            return r.json()["finish_line"][0][1]

        assert abs(line_y(t_ms=1000) - 130) <= 8
        assert abs(line_y(t_ms=0, frame_no=60) - 60) <= 8
        assert abs(line_y(frame_no=60) - 130) <= 8

    @pytest.mark.parametrize("band", [[0.9, 0.1], [-1, 0.5], [0.5, 2]])
    def test_rejects_impossible_band(self, client, band):
        r = client.post(f"/races/{self.race_id}/calibration/auto-detect", json={
            "video_path": "x.mp4", "expected_y_frac": band,
        })
        assert r.status_code == 422

    def test_export_race_not_found(self, client):
        r = client.get("/races/notexist/export.csv")
        assert r.status_code == 404


# ── Line finder ────────────────────────────────────────────────────

class TestLineFinder:
    def test_vertical_band_is_measured_across_the_frame(self):
        from app.extractors.video.linefinder import detect_finish_line

        frame = np.zeros((360, 640, 3), np.uint8)
        frame[20:340, 95:105] = 255  # the brighter, longer line, at x = 0.16
        frame[60:300, 475:485] = 255  # at x = 0.75
        (x1, _), (x2, _) = detect_finish_line(frame, orientation="vertical", expected_y_frac=(0.6, 0.9))
        assert abs(x1 - 480) <= 8 and abs(x2 - 480) <= 8

    def test_merges_fragments_drawn_in_opposite_directions(self):
        """179° and -179° are 2° apart; the old code saw 358° and kept two halves."""
        from app.extractors.video.linefinder import _merge_collinear

        merged = _merge_collinear([(200, 101, 0, 100), (400, 99, 210, 101)])
        assert len(merged) == 1
        x1, _, x2, _ = merged[0]
        assert abs(x2 - x1) > 390

    @pytest.mark.parametrize("orientation, segment", [
        ("horizontal", [300, 80, 10, 82]), ("vertical", [150, 170, 152, 10]),
    ])
    def test_line_direction_is_stable(self, monkeypatch, orientation, segment):
        """crossing_direction depends on which end comes first."""
        from app.extractors.video import linefinder

        monkeypatch.setattr(linefinder, "_run_lsd", lambda gray: np.array([segment], np.float32))
        start, end = linefinder.detect_finish_line(np.zeros((180, 320, 3), np.uint8), orientation=orientation)
        axis = 1 if orientation == "vertical" else 0
        assert start[axis] < end[axis]

    @pytest.mark.parametrize("shape", [(-1, 1, 4), (-1, 4)])
    def test_accepts_opencv_4_and_5_segment_arrays(self, monkeypatch, shape):
        from app.extractors.video import linefinder

        segments = np.array([[10, 80, 300, 80]], np.float32).reshape(shape)
        monkeypatch.setattr(linefinder, "_run_lsd", lambda gray: segments)
        frame = np.zeros((180, 320, 3), np.uint8)
        assert linefinder.detect_finish_line(frame) == ([10, 116], [300, 116])

    def test_keeps_different_angles_apart(self):
        from app.extractors.video.linefinder import _merge_collinear

        assert len(_merge_collinear([(0, 100, 200, 100), (100, 0, 100, 200)])) == 2

    def test_frame_past_the_end_is_the_last_one(self, make_video):
        from app.extractors.video.linefinder import extract_frame

        video = str(make_video(bar=None, frames=20))
        last = extract_frame(video, 19)
        assert last is not None and abs(float(last.mean()) - 19 * 8) < 6
        for past_end in ({"frame_no": 500}, {"t_ms": 60_000}):
            frame = extract_frame(video, **past_end)
            assert frame is not None and abs(float(frame.mean()) - float(last.mean())) < 3

    def test_frame_by_time(self, make_video):
        from app.extractors.video.linefinder import extract_frame

        frame = extract_frame(str(make_video(bar=None, frames=20, fps=10)), t_ms=1000)
        assert abs(float(frame.mean()) - 10 * 8) < 6

    def test_unreadable_file(self, tmp_path):
        from app.extractors.video.linefinder import extract_frame

        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"not a video")
        assert extract_frame(str(bad)) is None


# ── Race details ───────────────────────────────────────────────────

class TestRaceDetails:
    def test_rename(self, client, race_id):
        r = client.patch(f"/races/{race_id}", json={"name": "  Final  "})
        assert r.status_code == 200
        assert r.json()["name"] == "Final"
        assert client.get(f"/races/{race_id}").json()["name"] == "Final"
        assert client.patch(f"/races/{race_id}", json={"name": "   "}).status_code == 422
        assert client.patch("/races/nope", json={"name": "x"}).status_code == 404

    def test_created_at_is_utc(self, client, race_id):
        created = datetime.fromisoformat(client.get(f"/races/{race_id}").json()["created_at"])
        assert created.utcoffset() == timedelta(0)
        assert abs(datetime.now(timezone.utc) - created) < timedelta(minutes=1)

    @pytest.mark.parametrize("field, value", [
        ("finish_line", [[5, 5], [5, 5]]),
        ("finish_line", [[5, 5, 5], [6, 6]]),
        ("reading_zone", [[1, 1], [2, 2]]),
        ("roi_polygon", [[0, 0], [1], [2, 2]]),
    ])
    def test_rejects_unusable_calibration(self, client, race_id, field, value):
        body = dict(TestCalibration.VALID_CALIB, **{field: value})
        assert client.post(f"/races/{race_id}/calibration", json=body).status_code == 422

    def test_rejects_nan_coordinates(self, client, race_id):
        body = '{"roi_polygon": [[0,0],[1,0],[1,NaN]], "finish_line": [[0,0],[1,1]]}'
        r = client.post(f"/races/{race_id}/calibration", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 422

    def test_delete_removes_feedback_rows_and_files(self, client, race_id, data_dir, make_video):
        aid = add_arrival(race_id, bib="5")
        with get_session_factory()() as db:
            db.add(BibFeedback(race_id=race_id, arrival_id=aid, bib="5"))
            db.commit()
        with make_video().open("rb") as f:
            client.post(f"/races/{race_id}/upload", files={"file": ("clip.mp4", f)})
        folder = data_dir / "outputs" / race_id
        assert folder.is_dir()

        assert client.delete(f"/races/{race_id}").status_code == 204
        assert not folder.exists()
        with get_session_factory()() as db:
            for model in (Arrival, BibFeedback, AuditLog):
                assert db.query(model).filter(model.race_id == race_id).count() == 0

    def upload(self, client, race_id, video, name="clip.mp4"):
        with video.open("rb") as f:
            return Path(client.post(f"/races/{race_id}/upload", files={"file": (name, f)}).json()["path"])

    def test_delete_keeps_an_upload_another_race_uses(self, client, race_id, make_video):
        shared, own = (self.upload(client, race_id, make_video(), n) for n in ("shared.mp4", "own.mp4"))
        aid_file = shared.parents[1] / "run_1" / "frame.jpg"
        aid_file.parent.mkdir()
        aid_file.write_bytes(b"x")
        users = [client.post("/races", json={"name": n}).json()["id"] for n in "ab"]
        for user in users:
            assert client.patch(f"/races/{user}", json={"video_path": str(shared)}).status_code == 200

        assert client.delete(f"/races/{race_id}").status_code == 204
        assert shared.is_file() and not own.exists() and not aid_file.parent.exists()
        assert client.get(f"/races/{users[0]}/frame").status_code == 200

        # It goes with the last race that needs it
        client.delete(f"/races/{users[0]}")
        assert shared.is_file()
        client.delete(f"/races/{users[1]}")
        assert not shared.parents[1].exists()

    def test_delete_spares_videos_outside_the_output_folder(self, client, race_id, make_video):
        video = make_video()
        client.patch(f"/races/{race_id}", json={"video_path": str(video)})
        client.delete(f"/races/{race_id}")
        assert video.is_file()

    def test_patch_video_path(self, client, race_id, make_video, tmp_path):
        video = make_video()
        r = client.patch(f"/races/{race_id}", json={"video_path": str(video)})
        assert (r.status_code, r.json()["video_path"], r.json()["name"]) == (200, str(video), "Race")
        assert audit_actions(client, race_id)[0] == "set_video"
        for bad in ({}, {"name": None}, {"video_path": ""}, {"video_path": str(tmp_path / "no.mp4")},
                    {"video_path": "/etc/passwd"}, {"name": "New", "video_path": "/no.mp4"}):
            assert client.patch(f"/races/{race_id}", json=bad).status_code == 422, bad
        assert client.get(f"/races/{race_id}").json()["name"] == "Race"

    def test_calibration_size_follows_the_calibration(self, client, make_video):
        race = client.post("/races?width=640&height=360", json={"name": "Size"}).json()
        url = f"/races/{race['id']}/calibration"
        assert race["calibration_size"] == [640, 360]

        body = dict(TestCalibration.VALID_CALIB, calibration_size=[1920, 1080])
        assert client.post(url, json=body).json()["calibration_size"] == [1920, 1080]
        assert client.get(url).json()["calibration_size"] == [1920, 1080]
        for bad in ([1920], [0, 1080], [1920, 1080, 3]):
            assert client.post(url, json=dict(body, calibration_size=bad)).status_code == 422
        assert client.post(url, json=TestCalibration.VALID_CALIB).json()["calibration_size"] is None

        r = client.post(f"{url}/reset?width=1280&height=720")
        assert r.json()["calibration_size"] == [1280, 720]

        detect = {"video_path": str(make_video()), "expected_y_frac": [0.1, 0.9]}
        found = client.post(f"{url}/auto-detect", json={**detect, "save": False}).json()
        assert found["calibration_size"] == [320, 180]
        assert client.get(url).json()["calibration_size"] == [1280, 720]
        client.post(f"{url}/auto-detect", json=detect)
        saved = client.get(url).json()
        assert saved["calibration_size"] == [320, 180]
        # The region was drawn on the bigger frame and must not keep those pixels
        assert saved["roi_polygon"] == [[0, 0], [320, 0], [320, 180], [0, 180]]

    def test_delete_waits_for_the_pipeline(self, client, race_id, monkeypatch):
        from app.core import pipeline

        monkeypatch.setattr(pipeline, "stop_pipeline", lambda rid, wait=None: False)
        assert client.delete(f"/races/{race_id}").status_code == 409
        assert client.get(f"/races/{race_id}").status_code == 200

        waits = []
        monkeypatch.setattr(pipeline, "stop_pipeline", lambda rid, wait=None: waits.append(wait) or True)
        assert client.delete(f"/races/{race_id}").status_code == 204
        assert waits[0] > 0

    def test_foreign_keys_are_enforced(self, client):
        from sqlalchemy.exc import IntegrityError

        with pytest.raises(IntegrityError):
            add_arrival("no-such-race")

    def test_concurrent_writers_do_not_lock_each_other_out(self, client, race_id):
        """The pipeline thread inserts while people correct bibs."""
        aid = add_arrival(race_id)
        errors = []

        def insert():
            try:
                for i in range(25):
                    add_arrival(race_id, timestamp_ms=i)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=insert) for _ in range(4)]
        for t in threads:
            t.start()
        for i in range(25):
            assert client.patch(f"/races/{race_id}/arrivals/{aid}", json={"bib": str(i)}).status_code == 200
        for t in threads:
            t.join()
        assert errors == []
        assert len(listing(client, race_id)) == 101


# ── Frame endpoint ─────────────────────────────────────────────────

class TestFrame:
    def test_full_resolution_with_size_headers(self, client, race_id, make_video):
        video = make_video(size=(640, 360), bar=None)
        r = client.get(f"/races/{race_id}/frame", params={"path": str(video), "t_ms": 500},
                       headers={"Origin": "http://localhost:5173"})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "image/jpeg"
        assert (r.headers["x-frame-width"], r.headers["x-frame-height"]) == ("640", "360")
        assert "X-Frame-Width" in r.headers["access-control-expose-headers"]
        image = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (360, 640, 3)
        assert abs(float(image.mean()) - 15 * 8) < 8

    def test_absurd_time_gives_the_last_frame(self, client, race_id, make_video):
        video = str(make_video())
        r = client.get(f"/races/{race_id}/frame", params={"path": video, "t_ms": 1e308})
        assert r.status_code == 200
        for position in ({"t_ms": 1e308}, {"frame_no": 10**30}):
            r = client.post(f"/races/{race_id}/calibration/auto-detect", json={
                "video_path": video, "expected_y_frac": [0.1, 0.9], "save": False, **position})
            assert r.status_code == 200, r.text

    def test_defaults_to_race_video(self, client, race_id, make_video):
        assert client.get(f"/races/{race_id}/frame").status_code == 404
        with make_video().open("rb") as f:
            client.post(f"/races/{race_id}/upload", files={"file": ("clip.mp4", f)})
        assert client.get(f"/races/{race_id}/frame").status_code == 200

    def test_does_not_read_other_files(self, client, race_id, tmp_path):
        """ffmpeg renders text files as video; that must not expose them."""
        secret = tmp_path / "secret.txt"
        secret.write_text("password\n" * 50)
        for path in (secret, "/etc/passwd", tmp_path / "missing.mp4", tmp_path):
            assert client.get(f"/races/{race_id}/frame", params={"path": str(path)}).status_code == 404
        fake = tmp_path / "fake.mp4"
        fake.write_text("password\n" * 50)
        assert client.get(f"/races/{race_id}/frame", params={"path": str(fake)}).status_code == 422


# ── Upload ─────────────────────────────────────────────────────────

class TestUpload:
    def upload(self, client, race_id, name, content=b"some video bytes"):
        return client.post(f"/races/{race_id}/upload", files={"file": (name, content)})

    def files(self, data_dir, race_id):
        return sorted(p.name for p in (data_dir / "outputs" / race_id).glob("uploads/*"))

    def test_stores_file_and_sets_video_path(self, client, race_id):
        r = self.upload(client, race_id, "clip.MP4")
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) == {"path", "filename", "race_id"}
        with open(body["path"], "rb") as f:
            assert f.read() == b"some video bytes"
        assert client.get(f"/races/{race_id}").json()["video_path"] == body["path"]
        assert audit_actions(client, race_id)[0] == "upload_video"

    def test_same_name_twice_keeps_both(self, client, race_id, data_dir):
        self.upload(client, race_id, "clip.mp4")
        assert self.upload(client, race_id, "clip.mp4").json()["filename"] == "clip_1.mp4"
        assert self.files(data_dir, race_id) == ["clip.mp4", "clip_1.mp4"]

    @pytest.mark.parametrize("name, stored", [
        ("../../../evil.mp4", "evil.mp4"),
        ("C:\\videos\\Final 1.mov", "Final_1.mov"),
        ("Año nuevo; rm -rf $HOME.mp4", "Ano_nuevo_rm_-rf_HOME.mp4"),
        ("-i.mp4", "i.mp4"),
        ("決勝.mp4", "video.mp4"),
    ])
    def test_file_names_are_made_safe(self, client, race_id, data_dir, name, stored):
        assert self.upload(client, race_id, name).json()["filename"] == stored
        assert self.files(data_dir, race_id) == [stored]

    @pytest.mark.parametrize("name", ["notes.txt", "clip", "clip.mp4.exe", "clip."])
    def test_rejects_other_file_types(self, client, race_id, data_dir, name):
        assert self.upload(client, race_id, name).status_code == 415
        assert self.files(data_dir, race_id) == []

    def test_rejects_empty_file(self, client, race_id, data_dir):
        assert self.upload(client, race_id, "clip.mp4", b"").status_code == 422
        assert self.files(data_dir, race_id) == []

    def test_size_limit(self, client, race_id, data_dir, monkeypatch):
        from app.config import get_config

        monkeypatch.setattr(get_config().upload, "max_mb", 1)
        # Caught while copying, within the allowance for multipart headers
        assert self.upload(client, race_id, "clip.mp4", b"x" * (1024 * 1024 + 10)).status_code == 413
        # Caught from Content-Length, before the body is read
        assert self.upload(client, race_id, "clip.mp4", b"x" * (3 * 1024 * 1024)).status_code == 413
        assert self.files(data_dir, race_id) == []
        assert self.upload(client, race_id, "clip.mp4", b"x" * (1024 * 1024)).status_code == 200

    def test_failed_copy_leaves_nothing_behind(self, client, race_id, data_dir, monkeypatch):
        from app.api import upload

        class FullDisk(io.BytesIO):
            def write(self, _data):
                raise OSError(28, "No space left on device")

        real_open = upload._open_new

        def open_full(*args):
            real, dest = real_open(*args)
            real.close()
            return FullDisk(), dest

        monkeypatch.setattr(upload, "_open_new", open_full)
        r = self.upload(client, race_id, "clip.mp4")
        assert r.status_code == 507
        assert "No space left" in r.json()["detail"]
        assert self.files(data_dir, race_id) == []
        assert client.get(f"/races/{race_id}").json()["video_path"] is None


# ── Starting a run ─────────────────────────────────────────────────

class TestProcessStart:
    @pytest.fixture
    def started(self, monkeypatch):
        """Replace start_pipeline and record how it was called."""
        calls = []

        class Status(SimpleNamespace):
            def as_dict(self):
                return {"state": self.state, "frames_processed": 0, "total_frames": 90,
                        "arrivals_detected": 0, "error": None, "camera_moved": False}

        def fake(race_id, session_factory, input_type, source, options=None, on_ready=None):
            with session_factory() as db:
                calls.append({
                    "input_type": input_type, "input": source, "options": options,
                    "arrivals_at_start": db.query(Arrival).filter(Arrival.race_id == race_id).count(),
                    "on_ready": on_ready,
                })
            return SimpleNamespace(status=Status(state="running"))

        monkeypatch.setattr(processing, "start_pipeline", fake)
        # Reset looks for the detector, which the test environment may not have
        monkeypatch.setattr(processing, "find_spec", lambda name: object())
        return calls

    def test_file(self, client, race_id, make_video, started):
        video = make_video()
        r = client.post(f"/races/{race_id}/process/start", json={"input_type": "file", "input": str(video)})
        assert r.status_code == 200, r.text
        assert r.json() == {"state": "running", "frames_processed": 0, "total_frames": 90,
                            "arrivals_detected": 0, "error": None, "camera_moved": False}
        assert started[0]["input"] == str(video)
        assert client.get(f"/races/{race_id}").json()["video_path"] == str(video)
        assert audit_actions(client, race_id)[0] == "process_start"

    def test_stream(self, client, race_id, started):
        r = client.post(f"/races/{race_id}/process/start", json={
            "input_type": "rtmp", "input": "rtsp://cam.local/live", "options": {"width": 1280, "height": 720, "fps": 50},
        })
        assert r.status_code == 200, r.text
        assert started[0]["options"] == {"width": 1280, "height": 720, "fps": 50, "reset": False}
        assert client.get(f"/races/{race_id}").json()["video_path"] is None

    @pytest.mark.parametrize("url", ["file:///etc/passwd", "/etc/passwd", "concat:a|b", "rtmp://", "-i", "http://[bad"])
    def test_rejects_non_stream_urls(self, client, race_id, url):
        r = client.post(f"/races/{race_id}/process/start", json={"input_type": "rtmp", "input": url})
        assert r.status_code == 422

    def test_reset_keeps_confirmed_rows_in_time_order(self, client, race_id, make_video, started):
        add_arrival(race_id, timestamp_ms=1000, auto_position=1, status="AUTO_OK")
        confirmed = add_arrival(race_id, timestamp_ms=2000, auto_position=2, status="MANUAL_OK", bib="7")
        add_arrival(race_id, timestamp_ms=3000, auto_position=3, status="NEEDS_REVIEW")
        assert self.reset(client, race_id, make_video()).status_code == 200
        self.first_picture(started)
        assert [a["id"] for a in listing(client, race_id)] == [confirmed]

        first = add_arrival(race_id, timestamp_ms=1000, auto_position=1)
        third = add_arrival(race_id, timestamp_ms=3000, auto_position=2)
        assert [a["id"] for a in listing(client, race_id)] == [first, confirmed, third]

    def reset(self, client, race_id, source, input_type="file"):
        """Start a run that replaces the old results; it hasn't read a picture yet."""
        return client.post(f"/races/{race_id}/process/start", json={
            "input_type": input_type, "input": str(source), "options": {"reset": True},
        })

    def first_picture(self, started):
        """What the pipeline does, on its own session, once it can read the video."""
        with get_session_factory()() as db:
            started[-1]["on_ready"](db)
            db.commit()

    def test_reset_keeps_everything_a_person_touched(self, client, race_id, make_video, started):
        url = f"/races/{race_id}/arrivals"
        typed = client.post(url, json={"bib": "77", "timestamp_ms": 500}).json()["id"]
        corrected = add_arrival(race_id, bib="18", auto_position=1)
        client.patch(f"{url}/{corrected}", json={"bib": "13", "status": "MANUAL_OK"})
        for aid in (typed, corrected):  # sent back to review afterwards
            client.patch(f"{url}/{aid}", json={"status": "NEEDS_REVIEW"})
        untracked = add_arrival(race_id, track_id=None, timestamp_ms=1500)
        confirmed = add_arrival(race_id, status="MANUAL_OK", timestamp_ms=1600)
        add_arrival(race_id, status="NEEDS_REVIEW", timestamp_ms=1700)
        add_arrival(race_id, status="AUTO_OK", timestamp_ms=1800)

        assert self.reset(client, race_id, make_video()).status_code == 200
        self.first_picture(started)
        rows = listing(client, race_id)
        assert [a["id"] for a in rows] == [typed, corrected, untracked, confirmed]
        assert [a["bib"] for a in rows[:2]] == ["77", "13"]

    def test_failed_start_deletes_nothing(self, client, race_id, make_video, started, evidence, monkeypatch, tmp_path):
        saved = evidence(RED)
        aid = add_arrival(race_id, bib="7", auto_position=4, **saved)
        exemplar = client.post(f"/races/{race_id}/arrivals/{aid}/feedback").json()["crop_path"]
        confirmed = add_arrival(race_id, status="MANUAL_OK", auto_position=5, timestamp_ms=2000)
        before = listing(client, race_id)

        def unchanged():
            assert listing(client, race_id) == before
            assert Path(exemplar).is_file() and Path(saved["burst_dir"]).is_dir()
            assert client.get(f"/races/{race_id}").json()["video_path"] is None
            assert "process_start" not in audit_actions(client, race_id)
            return True

        broken = tmp_path / "broken.mp4"
        broken.write_bytes(b"not a video")
        assert self.reset(client, race_id, tmp_path / "missing.mp4").status_code == 422 and unchanged()
        assert self.reset(client, race_id, broken).status_code == 422 and unchanged()
        assert self.reset(client, race_id, "ftp://cam/live", "rtmp").status_code == 422 and unchanged()

        with monkeypatch.context() as mp:
            mp.setattr(processing, "find_spec", lambda name: None)
            assert self.reset(client, race_id, make_video()).status_code == 503 and unchanged()

        def refuse(*args, **kwargs):
            raise RuntimeError("The previous run is still stopping.")

        with monkeypatch.context() as mp:
            mp.setattr(processing, "start_pipeline", refuse)
            assert self.reset(client, race_id, make_video()).status_code == 409 and unchanged()

        # The same request works once nothing stands in the way
        assert self.reset(client, race_id, make_video()).status_code == 200
        self.first_picture(started)
        assert [a["id"] for a in listing(client, race_id)] == [confirmed]
        assert not Path(exemplar).exists() and not Path(saved["burst_dir"]).exists()

    def test_reset_waits_until_the_new_run_has_a_picture(self, client, race_id, started, evidence, monkeypatch):
        saved = evidence(RED)
        add_arrival(race_id, **saved)
        sent = []
        monkeypatch.setattr(processing.manager, "broadcast_sync", lambda rid, data: sent.append((rid, data)))
        assert self.reset(client, race_id, "rtmp://cam/live", "rtmp").status_code == 200
        assert len(listing(client, race_id)) == 1 and Path(saved["burst_dir"]).is_dir() and not sent

        with get_session_factory()() as db:
            started[0]["on_ready"](db)
            assert Path(saved["burst_dir"]).is_dir()  # the caller hasn't committed yet
            db.commit()
        assert listing(client, race_id) == [] and not Path(saved["burst_dir"]).exists()
        assert sent == [(race_id, {"type": "arrivals"})]
        assert "clear_arrivals" in audit_actions(client, race_id)

    def test_reset_removes_only_unused_evidence(self, client, race_id, make_video, started, evidence):
        old, kept = evidence(RED), evidence(BLUE)
        add_arrival(race_id, **old)
        add_arrival(race_id, **kept)
        add_arrival(race_id, status="MANUAL_OK", **kept)
        self.reset(client, race_id, make_video())
        self.first_picture(started)
        assert not Path(old["burst_dir"]).exists()
        assert Path(kept["burst_dir"]).exists()

    def test_without_reset_nothing_is_deleted(self, client, race_id, make_video, started):
        add_arrival(race_id)
        client.post(f"/races/{race_id}/process/start", json={"input_type": "file", "input": str(make_video())})
        assert started[0]["arrivals_at_start"] == 1 and started[0]["on_ready"] is None

    @pytest.mark.parametrize("state", ["running", "stopping"])
    def test_running_pipeline_is_not_restarted_or_reset(self, client, race_id, make_video, monkeypatch, state):
        add_arrival(race_id)
        busy = SimpleNamespace(status=SimpleNamespace(state=state))
        monkeypatch.setattr(processing, "get_pipeline", lambda _rid: busy)
        monkeypatch.setattr(processing, "find_spec", lambda name: object())
        r = client.post(f"/races/{race_id}/process/start", json={
            "input_type": "file", "input": str(make_video()), "options": {"reset": True},
        })
        assert r.status_code == 409
        assert len(listing(client, race_id)) == 1

    def test_status_of_unknown_race(self, client):
        assert client.get("/races/nope/process/status").status_code == 404


# ── Ranking ────────────────────────────────────────────────────────

class TestRanking:
    def check(self, client, race_id, ids):
        """List, export and positions must all tell the same story."""
        rows = listing(client, race_id)
        assert [a["id"] for a in rows] == ids
        assert [a["effective_position"] for a in rows] == list(range(1, len(ids) + 1))
        results = client.get(f"/races/{race_id}/export.json").json()["results"]
        assert [(x["position"], x["arrival_id"]) for x in results] == list(enumerate(ids, 1))

    def test_ties_and_missing_positions(self, client, race_id):
        b = add_arrival(race_id, auto_position=1, timestamp_ms=1050)
        a = add_arrival(race_id, auto_position=1, timestamp_ms=1000)
        c = add_arrival(race_id, auto_position=None, timestamp_ms=1100)
        self.check(client, race_id, [a, b, c])

    def test_second_clip_goes_after_the_first(self, client, race_id):
        """Timestamps restart with every clip; the detection order must win."""
        a = add_arrival(race_id, auto_position=1, timestamp_ms=50_000)
        b = add_arrival(race_id, auto_position=2, timestamp_ms=100)
        self.check(client, race_id, [a, b])

    def test_new_detections_go_behind_a_manual_order(self, client, race_id):
        a = add_arrival(race_id, auto_position=1, timestamp_ms=1000)
        b = add_arrival(race_id, auto_position=2, timestamp_ms=2000)
        client.post(f"/races/{race_id}/arrivals/reorder", json={"arrival_ids_in_order": [b, a]})
        c = add_arrival(race_id, auto_position=3, timestamp_ms=3000)
        self.check(client, race_id, [b, a, c])

    def test_manual_entry_slots_in_by_time(self, client, race_id):
        a = add_arrival(race_id, auto_position=1, timestamp_ms=1000)
        b = add_arrival(race_id, auto_position=2, timestamp_ms=2000)
        r = client.post(f"/races/{race_id}/arrivals", json={"timestamp_ms": 1500, "bib": " 12 "})
        assert r.status_code == 201, r.text
        new = r.json()
        assert (new["bib"], new["status"], new["effective_position"]) == ("12", "MANUAL_OK", 2)
        self.check(client, race_id, [a, new["id"], b])

        # Also once somebody has reordered
        client.post(f"/races/{race_id}/arrivals/reorder", json={"arrival_ids_in_order": [new["id"], a, b]})
        late = client.post(f"/races/{race_id}/arrivals", json={"timestamp_ms": 1800}).json()
        self.check(client, race_id, [new["id"], a, late["id"], b])

    def test_manual_entry_validation(self, client, race_id):
        url = f"/races/{race_id}/arrivals"
        assert client.post(url, json={"bib": "1"}).status_code == 422
        assert client.post(url, json={"timestamp_ms": -5}).status_code == 422
        assert client.post(url, json={"timestamp_ms": 5, "status": "MERGED"}).status_code == 422
        assert client.post("/races/nope/arrivals", json={"timestamp_ms": 5}).status_code == 404

    def test_partial_reorder_puts_listed_first(self, client, race_id):
        a, b, c, d = (add_arrival(race_id, auto_position=i, timestamp_ms=i * 1000) for i in range(1, 5))
        r = client.post(f"/races/{race_id}/arrivals/reorder", json={"arrival_ids_in_order": [c, a]})
        assert r.status_code == 200
        assert [x["manual_position"] for x in r.json()] == [1, 2, 3, 4]
        self.check(client, race_id, [c, a, b, d])

    def test_reorder_rejects_bad_ids(self, client, race_id):
        a = add_arrival(race_id, auto_position=1)
        url = f"/races/{race_id}/arrivals/reorder"
        assert client.post(url, json={"arrival_ids_in_order": [a, a]}).status_code == 422
        assert client.post(url, json={"arrival_ids_in_order": [a, "nope"]}).status_code == 404
        assert listing(client, race_id)[0]["manual_position"] is None

    def test_next_auto_position_after_delete(self, client, race_id, db):
        from app.models.ranking import next_auto_position

        assert next_auto_position(db, race_id) == 1
        a = add_arrival(race_id, auto_position=1)
        add_arrival(race_id, auto_position=2)
        client.delete(f"/races/{race_id}/arrivals/{a}")
        assert next_auto_position(db, race_id) == 3


class TestEditedFlag:
    def flag(self, client, race_id, aid):
        return next(a["edited"] for a in listing(client, race_id) if a["id"] == aid)

    def test_set_by_people_only(self, client, race_id):
        url = f"/races/{race_id}/arrivals"
        a, b, c, d = (add_arrival(race_id, auto_position=i, timestamp_ms=i) for i in range(1, 5))
        client.post(f"{url}/reorder", json={"arrival_ids_in_order": [d, c, b, a]})
        client.patch(f"{url}/{a}", json={})
        assert [self.flag(client, race_id, x) for x in (a, b, c, d)] == [False] * 4

        assert client.patch(f"{url}/{a}", json={"bib": "5"}).json()["edited"] is True
        assert client.patch(f"{url}/{b}", json={"status": "NEEDS_REVIEW"}).json()["edited"] is True
        assert client.post(f"{url}/merge", json={"keep_id": c, "merge_id": d}).json()["edited"] is True
        assert client.post(url, json={"timestamp_ms": 9}).json()["edited"] is True


# ── Merge ──────────────────────────────────────────────────────────

class TestMerge:
    def merge(self, client, race_id, keep, merge, **extra):
        return client.post(f"/races/{race_id}/arrivals/merge", json={"keep_id": keep, "merge_id": merge, **extra})

    def test_with_itself_is_refused(self, client, race_id):
        a = add_arrival(race_id, auto_position=1)
        assert self.merge(client, race_id, a, a).status_code == 400
        assert [x["id"] for x in listing(client, race_id)] == [a]

    @pytest.mark.parametrize("sent, expected", [({}, "7"), ({"bib": None}, "7"), ({"bib": ""}, None), ({"bib": "9"}, "9")])
    def test_bib_of_the_kept_row(self, client, race_id, sent, expected):
        a, b = add_arrival(race_id, auto_position=1, bib="7"), add_arrival(race_id, auto_position=2, bib="8")
        assert self.merge(client, race_id, a, b, **sent).json()["bib"] == expected

    def test_merged_rows_cannot_be_merged_again(self, client, race_id):
        a, b, c = (add_arrival(race_id, auto_position=i, timestamp_ms=i) for i in (1, 2, 3))
        assert self.merge(client, race_id, a, b).status_code == 200
        assert self.merge(client, race_id, c, b).status_code == 409
        assert self.merge(client, race_id, b, c).status_code == 409
        assert len(listing(client, race_id)) == 2

    @pytest.mark.parametrize("reorder_first", [False, True])
    def test_takes_the_better_position(self, client, race_id, reorder_first):
        a, b, c, d = (add_arrival(race_id, auto_position=i, timestamp_ms=i * 1000) for i in range(1, 5))
        order = [a, b, c, d]
        if reorder_first:
            order = [d, b, c, a]
            client.post(f"/races/{race_id}/arrivals/reorder", json={"arrival_ids_in_order": order})
        keep, gone = order[3], order[1]
        r = self.merge(client, race_id, keep, gone)
        assert r.status_code == 200
        assert r.json()["effective_position"] == 2
        assert r.json()["status"] == "MANUAL_OK"
        assert [x["id"] for x in listing(client, race_id)] == [order[0], keep, order[2]]

    def test_keeps_earliest_time_and_evidence(self, client, race_id):
        seen = add_arrival(race_id, auto_position=1, timestamp_ms=1000, bib="9", bbox=[1, 2, 3, 4],
                           crossing_frame_path="x.jpg", bib_crop_path="c.jpg")
        typed = client.post(f"/races/{race_id}/arrivals", json={"timestamp_ms": 1200}).json()["id"]
        body = self.merge(client, race_id, typed, seen).json()
        assert (body["timestamp_ms"], body["bib"], body["bbox"]) == (1000, "9", [1, 2, 3, 4])
        assert body["crossing_frame_path"] == "x.jpg"

    def test_explicit_bib_wins(self, client, race_id):
        a = add_arrival(race_id, auto_position=1, bib="1")
        b = add_arrival(race_id, auto_position=2, bib="2")
        assert self.merge(client, race_id, a, b, bib="3").json()["bib"] == "3"

    def test_chain_points_at_the_final_row(self, client, race_id, db):
        a, b, c = (add_arrival(race_id, auto_position=i, timestamp_ms=i) for i in (1, 2, 3))
        self.merge(client, race_id, b, c)
        self.merge(client, race_id, a, b)
        assert db.get(Arrival, c).merged_into == a

    def test_giving_a_merged_row_a_status_brings_it_back(self, client, race_id):
        a, b = (add_arrival(race_id, auto_position=i, timestamp_ms=i) for i in (1, 2))
        self.merge(client, race_id, a, b)
        r = client.patch(f"/races/{race_id}/arrivals/{b}", json={"status": "MANUAL_OK"})
        assert (r.json()["merged_into"], r.json()["effective_position"]) == (None, 2)


# ── Editing a bib ──────────────────────────────────────────────────

class TestPatchBib:
    def test_empty_clears(self, client, race_id):
        aid = add_arrival(race_id, bib="42")
        for blank in ("", "   "):
            assert client.patch(f"/races/{race_id}/arrivals/{aid}", json={"bib": blank}).json()["bib"] is None

    def test_trimmed_and_limited(self, client, race_id):
        aid = add_arrival(race_id)
        url = f"/races/{race_id}/arrivals/{aid}"
        assert client.patch(url, json={"bib": " 12345678 "}).json()["bib"] == "12345678"
        assert client.patch(url, json={"bib": "123456789"}).status_code == 422
        assert client.patch(url, json={"bib": "1\u00002"}).status_code == 422
        assert client.patch(url, json={"status": "AUTO_OK"}).json()["bib"] == "12345678"


# ── Evidence images ────────────────────────────────────────────────

@pytest.fixture
def evidence(tmp_path):
    """Save a crossing frame with one coloured rider, and optionally the bib crop."""
    def make(colour, crop=True):
        folder = tmp_path / f"track_{colour}"
        folder.mkdir(exist_ok=True)
        frame = np.full((180, 320, 3), 90, np.uint8)
        frame[40:140, 100:160] = colour
        for i in range(3):
            cv2.imwrite(str(folder / f"frame_{i:04d}_ts{i}.jpg"), frame)
        values = {"crossing_frame_path": str(folder / "frame_0001_ts1.jpg"), "burst_dir": str(folder),
                  "bbox": [100, 40, 160, 140]}
        if crop:
            values["bib_crop_path"] = str(folder / "bib_crop.jpg")
            cv2.imwrite(values["bib_crop_path"], frame[60:90, 110:150])
        return values

    return make


RED, BLUE, GREEN = (0, 0, 220), (220, 0, 0), (0, 200, 0)


class TestEvidence:
    def test_image_crop_and_burst(self, client, race_id, evidence):
        aid = add_arrival(race_id, **evidence(RED))
        row = listing(client, race_id)[0]
        assert (row["has_image"], row["has_crop"], row["bbox"]) == (True, True, [100, 40, 160, 140])
        base = f"/races/{race_id}/arrivals/{aid}"
        for url in (f"{base}/image", f"{base}/crop"):
            r = client.get(url)
            assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
        frames = client.get(f"{base}/burst").json()["frames"]
        assert frames == [f"{base}/burst/{n}" for n in range(3)]
        assert client.get(frames[2]).content[:2] == b"\xff\xd8"
        assert client.get(f"{base}/burst/3").status_code == 404

    def test_nothing_saved(self, client, race_id):
        aid = add_arrival(race_id, crossing_frame_path="gone.jpg", bib_crop_path="gone.jpg", burst_dir="gone")
        row = listing(client, race_id)[0]
        assert (row["has_image"], row["has_crop"]) == (False, False)
        base = f"/races/{race_id}/arrivals/{aid}"
        assert client.get(f"{base}/crop").status_code == 404
        assert client.get(f"{base}/burst").json() == {"frames": []}


# ── Feedback gallery ───────────────────────────────────────────────

class TestFeedback:
    def confirm(self, client, race_id, aid):
        return client.post(f"/races/{race_id}/arrivals/{aid}/feedback")

    def test_similarity_is_about_the_crop_not_the_frame(self, client, race_id, evidence):
        """Same background, different jersey: whole frames would score ~1."""
        first = add_arrival(race_id, bib="7", **evidence(RED))
        assert self.confirm(client, race_id, first).json()["gallery_confidence"] is None

        same = add_arrival(race_id, bib="7", **evidence((0, 0, 221)))
        other = add_arrival(race_id, bib="7", **evidence(BLUE))
        assert self.confirm(client, race_id, same).json()["gallery_confidence"] > 0.9
        assert self.confirm(client, race_id, other).json()["gallery_confidence"] < 0.8

    def test_own_exemplar_does_not_count(self, client, race_id, evidence):
        aid = add_arrival(race_id, bib="7", **evidence(RED))
        for _ in range(2):
            r = self.confirm(client, race_id, aid)
            assert r.status_code == 201
            assert r.json()["gallery_confidence"] is None
        assert client.get(f"/races/{race_id}/arrivals/{aid}/feedback").json()["exemplar_count"] == 1

    def test_falls_back_to_the_box_then_404(self, client, race_id, evidence):
        aid = add_arrival(race_id, bib="7", **evidence(RED, crop=False))
        saved = cv2.imread(self.confirm(client, race_id, aid).json()["crop_path"])
        assert saved.shape == (100, 60, 3)
        bare = add_arrival(race_id, bib="8", crossing_frame_path=evidence(RED)["crossing_frame_path"])
        assert self.confirm(client, race_id, bare).status_code == 404

    @pytest.mark.parametrize("bib", ["../../x", "..", "/etc", "a\\b"])
    def test_bib_cannot_escape_the_race_folder(self, client, race_id, evidence, data_dir, bib):
        aid = add_arrival(race_id, bib=bib, **evidence(RED))
        saved = self.confirm(client, race_id, aid).json()["crop_path"]
        folder = (data_dir / "outputs" / race_id / "feedback").resolve()
        assert folder in Path(saved).resolve().parents

    def test_write_failure_is_reported(self, client, race_id, evidence, monkeypatch):
        aid = add_arrival(race_id, bib="7", **evidence(RED))
        monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
        assert self.confirm(client, race_id, aid).status_code == 500
        with get_session_factory()() as db:
            assert db.query(BibFeedback).filter(BibFeedback.arrival_id == aid).count() == 0

    def test_correcting_the_bib_moves_the_exemplar(self, client, race_id, evidence, db):
        import os

        aid = add_arrival(race_id, bib="7", **evidence(RED))
        old_path = self.confirm(client, race_id, aid).json()["crop_path"]
        client.patch(f"/races/{race_id}/arrivals/{aid}", json={"bib": "17"})
        row = db.query(BibFeedback).filter(BibFeedback.arrival_id == aid).one()
        assert row.bib == "17"
        assert os.path.isfile(row.crop_path) and "/17/" in row.crop_path
        assert not os.path.exists(old_path)

        client.patch(f"/races/{race_id}/arrivals/{aid}", json={"bib": ""})
        db.expire_all()
        assert db.query(BibFeedback).filter(BibFeedback.arrival_id == aid).count() == 0

    def test_deleting_an_arrival_removes_its_exemplar(self, client, race_id, evidence, db):
        aid = add_arrival(race_id, bib="7", **evidence(RED))
        self.confirm(client, race_id, aid)
        client.delete(f"/races/{race_id}/arrivals/{aid}")
        assert db.query(BibFeedback).filter(BibFeedback.arrival_id == aid).count() == 0

    def test_needs_confirmed_bib(self, client, race_id, evidence):
        assert self.confirm(client, race_id, add_arrival(race_id, **evidence(RED))).status_code == 400
        unsure = add_arrival(race_id, bib="7", status="NEEDS_REVIEW", **evidence(RED))
        assert self.confirm(client, race_id, unsure).status_code == 400


# ── Audit log ──────────────────────────────────────────────────────

class TestAudit:
    def test_every_change_is_logged_newest_first(self, client, race_id):
        base = f"/races/{race_id}"
        client.patch(base, json={"name": "New"})
        client.post(f"{base}/calibration", json=TestCalibration.VALID_CALIB)
        client.post(f"{base}/calibration/reset")
        a, b = (client.post(f"{base}/arrivals", json={"timestamp_ms": t}).json()["id"] for t in (1, 2))
        client.patch(f"{base}/arrivals/{a}", json={"bib": "5"})
        client.post(f"{base}/arrivals/reorder", json={"arrival_ids_in_order": [b, a]})
        client.post(f"{base}/arrivals/merge", json={"keep_id": a, "merge_id": b})
        client.delete(f"{base}/arrivals/{a}")

        rows = client.get(f"{base}/audit").json()
        assert [r["action"] for r in rows][::-1] == [
            "create_race", "rename_race", "set_calibration", "reset_calibration",
            "create_arrival", "create_arrival", "patch_arrival", "reorder", "merge", "delete_arrival",
        ]
        assert set(rows[0]) == {"id", "arrival_id", "action", "detail", "created_at"}
        assert rows[3]["detail"] == {"bib_old": None, "bib_new": "5"}
        assert datetime.fromisoformat(rows[0]["created_at"]).utcoffset() == timedelta(0)

    def test_limit(self, client, race_id):
        client.patch(f"/races/{race_id}", json={"name": "New"})
        assert audit_actions(client, race_id) == ["rename_race", "create_race"]
        assert len(client.get(f"/races/{race_id}/audit?limit=1").json()) == 1
        assert client.get(f"/races/{race_id}/audit?limit=0").status_code == 422
        assert client.get("/races/nope/audit").status_code == 404


# ── Export contents ────────────────────────────────────────────────

class TestExportContents:
    def rows(self, client, race_id):
        return list(csv.DictReader(io.StringIO(client.get(f"/races/{race_id}/export.csv").text)))

    def test_columns_times_and_gaps(self, client, race_id):
        for i, ms in enumerate((65_250.4, 65_400.0, 3_725_999.7), 1):
            add_arrival(race_id, auto_position=i, timestamp_ms=ms, bib=str(i))
        header = client.get(f"/races/{race_id}/export.csv").text.splitlines()[0]
        assert header == ("position,bib,timestamp_ms,confidence,status,auto_position,"
                          "manual_position,arrival_id,time,gap_to_winner")
        rows = self.rows(client, race_id)
        assert [r["time"] for r in rows] == ["1:05.250", "1:05.400", "1:02:06.000"]
        assert [r["gap_to_winner"] for r in rows] == ["0:00.000", "0:00.150", "1:01:00.749"]
        results = client.get(f"/races/{race_id}/export.json").json()["results"]
        assert [(r["time"], r["gap_to_winner"]) for r in results] == [(r["time"], r["gap_to_winner"]) for r in rows]
        assert results[1]["gap_to_winner_ms"] == 149.6

    def test_formulas_are_neutralised(self, client, race_id):
        for i, bib in enumerate(("=1+1", "+1", "-1", "@SUM", "A1"), 1):
            add_arrival(race_id, auto_position=i, bib=bib)
        assert [r["bib"] for r in self.rows(client, race_id)] == ["'=1+1", "'+1", "'-1", "'@SUM", "A1"]

    def test_filename_carries_the_race_name_safely(self, client):
        name = 'Año "Final"\r\nX-Evil: 1/2'
        rid = client.post("/races", json={"name": name}).json()["id"]
        r = client.get(f"/races/{rid}/export.csv")
        disposition = r.headers["content-disposition"]
        assert f'filename="Ano_Final_X_Evil_1_2_{rid}_results.csv"' in disposition
        assert "filename*=UTF-8''A%C3%B1o" in disposition
        assert "x-evil" not in r.headers
        json_export = client.get(f"/races/{rid}/export.json")
        assert json_export.headers["content-disposition"] == disposition.replace(".csv", ".json")


# ── App setup ──────────────────────────────────────────────────────

class TestAppSetup:
    def test_ready_reports_parts(self, client, monkeypatch):
        from app.api import health

        monkeypatch.setattr(health, "find_spec", lambda name: object())
        assert client.get("/health/ready").json() == {
            "status": "ok", "database": "ok", "detector": "ok", "ocr_engine": "easyocr"}
        monkeypatch.setattr(health, "find_spec", lambda name: None)
        r = client.get("/health/ready")
        assert r.status_code == 200
        assert r.json() == {"status": "degraded", "database": "ok", "detector": "missing",
                            "ocr_engine": "easyocr (not installed)"}

    def test_ready_without_database(self, client):
        from sqlalchemy.exc import OperationalError

        from app.main import app
        from app.models import get_db

        class Down:
            def execute(self, *_):
                raise OperationalError("SELECT 1", {}, Exception("down"))

        app.dependency_overrides[get_db] = lambda: Down()
        try:
            r = client.get("/health/ready")
        finally:
            app.dependency_overrides.clear()
        assert r.status_code == 503
        assert r.json()["status"] == r.json()["database"] == "unavailable"

    def test_cors_defaults_allow_local_dev_only(self, client):
        def allowed(origin):
            return client.get("/health", headers={"Origin": origin}).headers.get("access-control-allow-origin")

        assert allowed("http://localhost:5173") == "http://localhost:5173"
        assert allowed("http://127.0.0.1:4000") == "http://127.0.0.1:4000"
        assert allowed("https://evil.example") is None
        assert allowed("http://localhost.evil.example") is None

    def test_cors_is_configurable(self, monkeypatch):
        from app.main import cors_settings

        monkeypatch.setenv("FINISHLINE_CORS_ORIGINS", "https://a.example/, https://b.example")
        settings = cors_settings()
        assert settings["allow_origins"] == ["https://a.example", "https://b.example"]
        assert settings["allow_origin_regex"] is None  # localhost is no longer let in
        assert settings["allow_credentials"] is True

        monkeypatch.setenv("FINISHLINE_CORS_ORIGINS", "*")
        assert cors_settings()["allow_credentials"] is False

    def test_index_without_and_with_build(self, client, tmp_path, monkeypatch):
        from app.api import frontend

        monkeypatch.setattr(frontend, "FRONTEND_DIST", tmp_path)
        assert "npm run build" in client.get("/").text
        (tmp_path / "index.html").write_text("<p>built</p>")
        assert client.get("/").text == "<p>built</p>"

    def test_unknown_asset_is_404(self, client):
        assert client.get("/static/assets/nope.js").status_code == 404

    def test_lifespan_binds_the_loop_and_stops_pipelines(self, data_dir, monkeypatch):
        from fastapi.testclient import TestClient

        import app.main as main

        events = []
        monkeypatch.setattr(main.ws_manager, "bind_loop", lambda loop: events.append(("bind", loop.is_running())))
        monkeypatch.setattr(main.ws_manager, "unbind_loop", lambda: events.append("unbind"))
        monkeypatch.setattr(main, "stop_all", lambda wait: events.append(("stop", wait > 0)))
        with TestClient(main.app):
            assert events == [("bind", True)]
        assert events == [("bind", True), ("stop", True), "unbind"]
