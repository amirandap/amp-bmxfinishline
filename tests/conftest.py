"""Shared fixtures.  Nothing a test does may touch the real data/ folder."""

from __future__ import annotations

import os
import tempfile

# Before any app import: the config is read once, and an early get_engine() would
# otherwise open the developer's own database.
_session_dir = tempfile.TemporaryDirectory(prefix="finishline-tests-", ignore_cleanup_errors=True)
os.environ["DATABASE_URL"] = f"sqlite:///{_session_dir.name}/session.db"
os.environ["FINISHLINE_OUTPUT_BASE_DIR"] = f"{_session_dir.name}/outputs"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _forget_config() -> None:
    import app.config
    import app.models

    app.models.reset_engine()
    app.config._cfg = None


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Point database and outputs at a fresh folder for the tests of one module."""
    root = tmp_path_factory.mktemp("data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DATABASE_URL", f"sqlite:///{root}/test.db")
        mp.setenv("FINISHLINE_OUTPUT_BASE_DIR", str(root / "outputs"))
        _forget_config()
        yield root
    _forget_config()


@pytest.fixture(scope="module")
def client(data_dir):
    """The real app, lifespan included, on the module's own database."""
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def db(client):
    """A session on the database *client* uses, for rows the API can't create."""
    from app.models import get_session_factory

    with get_session_factory()() as session:
        yield session


@pytest.fixture
def make_video(tmp_path):
    """Write a small clip with a bright bar and return its path."""
    import cv2
    import numpy as np

    def make(name="clip.mp4", *, size=(320, 180), frames=30, fps=30, bar="horizontal", at=60):
        w, h = size
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        assert writer.isOpened()
        for i in range(frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            if bar == "horizontal":
                frame[at - 5:at + 5, 30:w - 30] = 255
            elif bar == "vertical":
                frame[20:h - 10, at - 5:at + 5] = 255
            else:  # brightness tells which frame this is
                frame[:] = i * 8
            writer.write(frame)
        writer.release()
        return path

    return make
