"""Candidate photos: the extractor, the upload endpoint and a run over uploaded photos."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest
from PIL import Image

from app.core import ocr, recorder
from app.extractors.photos import load_candidates


def jpeg(value: int = 40, taken: str | None = None, subsec: str | None = None) -> bytes:
    image = Image.fromarray(np.full((60, 80, 3), value, dtype=np.uint8))
    exif = Image.Exif()
    if taken:
        tags = exif.get_ifd(0x8769)
        tags[36867] = taken
        if subsec:
            tags[37521] = subsec
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


class Engine:
    def ensure_ready(self):
        return "fake"

    def read(self, image):
        return [("27", 0.95)]


@pytest.fixture(autouse=True)
def fake_ocr(monkeypatch):
    monkeypatch.setattr(recorder, "get_ocr_engine", lambda name: Engine())
    monkeypatch.setattr(ocr, "get_ocr_engine", lambda name: Engine())


def test_photos_are_ordered_and_timed_by_capture_time(tmp_path):
    (tmp_path / "a.jpg").write_bytes(jpeg(10, "2026:12:26 10:00:01", "500"))
    (tmp_path / "b.jpg").write_bytes(jpeg(20, "2026:12:26 10:00:00", "250"))

    batch = load_candidates(tmp_path)
    candidates = list(batch.candidates())

    assert batch.total == 2 and batch.untimed == 0
    assert [c.timestamp_ms for c, _ in candidates] == [0.0, 1250.0]
    assert [c.observed for c, _ in candidates] == [True, True]
    assert all(c.detection is None for c, _ in candidates)


def test_photos_without_capture_time_follow_file_names(tmp_path):
    for name in ("photo10.jpg", "photo2.jpg"):
        (tmp_path / name).write_bytes(jpeg())

    batch = load_candidates(tmp_path)

    assert batch.untimed == 2
    assert [p.name for p in batch.paths] == ["photo2.jpg", "photo10.jpg"]
    assert [c.observed for c, _ in batch.candidates()] == [False, False]


def upload(client, race, *files):
    return client.post(f"/races/{race}/photos", files=[("files", f) for f in files])


def finish(client, race):
    for _ in range(200):
        status = client.get(f"/races/{race}/process/status").json()
        if status["state"] not in ("running", "stopping"):
            return status
        time.sleep(0.05)
    raise AssertionError("the run didn't end")


def test_uploaded_photos_become_arrivals_without_calibration(client):
    race = client.post("/races", json={"name": "Photos"}).json()["id"]
    sent = upload(
        client, race,
        ("late.jpg", jpeg(10, "2026:12:26 10:00:02"), "image/jpeg"),
        ("early.jpg", jpeg(20, "2026:12:26 10:00:00"), "image/jpeg"),
    )
    assert sent.status_code == 200 and sent.json()["count"] == 2

    started = client.post(f"/races/{race}/process/start", json={
        "input_type": "photos", "input": sent.json()["path"], "options": {"reset": True},
    })
    assert started.status_code == 200, started.text
    assert finish(client, race)["state"] == "finished"

    arrivals = client.get(f"/races/{race}/arrivals").json()
    assert [a["timestamp_ms"] for a in arrivals] == [0.0, 2000.0]
    assert [a["bib"] for a in arrivals] == ["27", "27"]
    # One picture is never enough to approve a number by itself
    assert [a["status"] for a in arrivals] == ["NEEDS_REVIEW", "NEEDS_REVIEW"]
    assert all(a["has_image"] for a in arrivals)


@pytest.mark.parametrize("name,content,code", [
    ("notes.txt", b"hello", 415),
    ("broken.jpg", b"not a picture", 422),
])
def test_upload_refuses_what_is_not_a_photo(client, name, content, code):
    race = client.post("/races", json={"name": "Bad"}).json()["id"]
    assert upload(client, race, (name, content, "image/jpeg")).status_code == code


def test_a_run_only_reads_folders_uploaded_to_the_race(client, tmp_path):
    race = client.post("/races", json={"name": "Elsewhere"}).json()["id"]
    (tmp_path / "a.jpg").write_bytes(jpeg())

    answer = client.post(f"/races/{race}/process/start", json={"input_type": "photos", "input": str(tmp_path)})

    assert answer.status_code == 422
