"""Video upload endpoint – saves an uploaded file to disk for later processing."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from fastapi.routing import APIRoute
from sqlalchemy.orm import Session

from app.api.common import audit, get_race_or_404, race_dir
from app.config import get_config
from app.models import get_db

logger = logging.getLogger(__name__)

_CHUNK = 4 * 1024 * 1024
# Multipart boundaries and headers around the file in the request body
_BODY_OVERHEAD = 64 * 1024


def _max_bytes() -> int:
    return int(get_config().upload.max_mb * 1024 * 1024)


def _too_large() -> HTTPException:
    return HTTPException(413, f"The file is larger than the {get_config().upload.max_mb} MB limit")


class _SizeCheckedRoute(APIRoute):
    """Refuse an oversized upload from its Content-Length.

    FastAPI spools the whole body to a temp file before the endpoint runs, which
    for a video that is too large takes minutes and may fill the disk.
    """

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def checked(request: Request):
            length = request.headers.get("content-length", "")
            if length.isdigit() and int(length) > _max_bytes() + _BODY_OVERHEAD:
                raise _too_large()
            return await handler(request)

        return checked


router = APIRouter(prefix="/races/{race_id}/upload", tags=["upload"], route_class=_SizeCheckedRoute)


def _safe_filename(name: str | None) -> tuple[str, str]:
    """(stem, extension) made only of characters every OS and shell can handle."""
    # Browsers on Windows may send backslashes, which Path keeps on Linux
    base = re.split(r"[/\\]", name or "")[-1]
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode()
    # Not Path.suffix: a name in another alphabet is just ".mp4" by now
    stem, dot, extension = base.rpartition(".")
    if not dot:
        stem, extension = base, ""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:100]
    return stem or "video", (dot + extension).lower()


def _open_new(folder: Path, stem: str, suffix: str) -> tuple[BinaryIO, Path]:
    """Create a file that doesn't exist yet, numbering the name if needed."""
    n = 0
    while True:
        dest = folder / (f"{stem}_{n}{suffix}" if n else f"{stem}{suffix}")
        try:
            # "x" makes claiming the name atomic: two uploads can't share a file
            return dest.open("xb"), dest
        except FileExistsError:
            n += 1


# Not async: copying gigabytes in a coroutine would freeze every other request
@router.post("", summary="Upload a video file for processing")
def upload_video(
    race_id: str,
    file: UploadFile = File(..., description="MP4 / MOV video file"),
    db: Session = Depends(get_db),
):
    """
    Upload a video file and store it under
    ``data/outputs/{race_id}/uploads/``.

    Returns the server-side path that can be passed directly to
    ``POST /races/{race_id}/process/start`` as the ``input`` field.  It also
    becomes the race's ``video_path``.
    """
    race = get_race_or_404(db, race_id)

    stem, suffix = _safe_filename(file.filename)
    allowed = [e.lower() for e in get_config().upload.extensions]
    if suffix not in allowed:
        raise HTTPException(415, f"Not a supported video file ({suffix or 'no extension'}). Use one of: {', '.join(allowed)}")

    upload_dir = race_dir(race_id) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    fout, dest = _open_new(upload_dir, stem, suffix)
    try:
        with fout:
            size = 0
            while chunk := file.file.read(_CHUNK):
                size += len(chunk)
                if size > _max_bytes():
                    raise _too_large()
                fout.write(chunk)
        if size == 0:
            raise HTTPException(422, "The file is empty")

        # A long upload leaves time for somebody to delete the race
        db.expire_all()
        race = get_race_or_404(db, race_id)
        path = str(dest.resolve())
        race.video_path = path
        audit(db, race_id, "upload_video", {"filename": dest.name, "bytes": size})
        db.commit()
    except BaseException as exc:
        dest.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            logger.exception("Upload failed")
            raise HTTPException(507, f"Could not store the video: {exc.strerror or exc}") from exc
        raise

    return {
        "path": path,
        "filename": dest.name,
        "race_id": race_id,
    }
