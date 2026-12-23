"""Helpers shared by the API routers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.config import get_config
from app.models.tables import Arrival, AuditLog, Race

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Containers an action camera or broadcast recorder writes that are fine to read
# from disk even though /upload doesn't take them.
_EXTRA_VIDEO_EXTENSIONS = {".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".3gp", ".wmv"}


def get_race_or_404(db: Session, race_id: str) -> Race:
    race = db.get(Race, race_id)
    if not race:
        raise HTTPException(404, "Race not found")
    return race


def get_arrival_or_404(db: Session, race_id: str, arrival_id: str, detail: str = "Arrival not found") -> Arrival:
    arrival = db.get(Arrival, arrival_id)
    if not arrival or arrival.race_id != race_id:
        raise HTTPException(404, detail)
    return arrival


def audit(db: Session, race_id: str, action: str, detail: Any = None, arrival_id: str | None = None) -> None:
    """Add an audit row to the caller's transaction."""
    db.add(AuditLog(race_id=race_id, arrival_id=arrival_id, action=action, detail=detail))


def race_dir(race_id: str) -> Path:
    """Folder that holds everything the app wrote for one race."""
    return Path(get_config().output.base_dir) / race_id


def is_file(path: str | None) -> bool:
    return bool(path) and os.path.isfile(path)


def find_video(path: str) -> str | None:
    """Absolute path of a video file on this machine, or None.

    Clients may name any video the server can read: the tool runs on the
    operator's own laptop and has no login.  Only video extensions pass, because
    ffmpeg also "plays" text files and images, which would turn the frame endpoint
    into a reader for arbitrary files.
    """
    if "\x00" in path:
        return None
    allowed = {e.lower() for e in get_config().upload.extensions} | _EXTRA_VIDEO_EXTENSIONS
    given = Path(path).expanduser()
    # "/videos/clip.mov" is also the URL of <project>/videos/clip.mov
    relative = Path(path.lstrip("/"))
    for candidate in (given, relative, PROJECT_ROOT / relative):
        if candidate.suffix.lower() in allowed and candidate.is_file():
            return str(candidate.resolve())
    return None
