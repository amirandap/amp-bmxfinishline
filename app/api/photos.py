"""Upload of candidate photos, one per participant."""

from __future__ import annotations

import shutil
import uuid

import cv2
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.common import audit, get_race_or_404, race_dir
from app.api.upload import _CHUNK, _SizeCheckedRoute, _max_bytes, _open_new, _safe_filename, _too_large
from app.extractors.photos import PHOTO_EXTENSIONS
from app.models import get_db

router = APIRouter(prefix="/races/{race_id}/photos", tags=["photos"], route_class=_SizeCheckedRoute)


# Not async, like the video upload: copying would freeze every other request
@router.post("", summary="Upload candidate photos")
def upload_photos(
    race_id: str,
    files: list[UploadFile] = File(..., description="JPEG / PNG, one per participant"),
    db: Session = Depends(get_db),
):
    """Store one batch in its own folder.  The returned path is the ``input`` of
    ``POST /races/{race_id}/process/start`` with ``input_type: "photos"``."""
    get_race_or_404(db, race_id)
    names = [_safe_filename(f.filename) for f in files]
    if any(suffix not in PHOTO_EXTENSIONS for _, suffix in names):
        raise HTTPException(415, f"Only photos are accepted: {', '.join(PHOTO_EXTENSIONS)}")

    folder = race_dir(race_id) / "uploads" / f"photos_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    try:
        total = 0
        for file, (stem, suffix) in zip(files, names):
            out, dest = _open_new(folder, stem, suffix)
            with out:
                while chunk := file.file.read(_CHUNK):
                    total += len(chunk)
                    if total > _max_bytes():
                        raise _too_large()
                    out.write(chunk)
            if cv2.imread(str(dest), cv2.IMREAD_REDUCED_COLOR_8) is None:
                raise HTTPException(422, f"Not a readable photo: {file.filename}")
        audit(db, race_id, "upload_photos", {"count": len(files), "bytes": total})
        db.commit()
    except BaseException as exc:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, OSError):
            raise HTTPException(507, f"Could not store the photos: {exc.strerror or exc}") from exc
        raise
    return {"path": str(folder.resolve()), "count": len(files), "race_id": race_id}
