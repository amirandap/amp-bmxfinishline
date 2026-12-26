"""Race CRUD, calibration, calibration-frame and audit-log endpoints."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.api.common import audit, find_video, get_race_or_404, race_dir
from app.api.ws import manager
from app.models import get_db
from app.models.tables import AuditLog, Race
from app.schemas import (
    AuditOut,
    AutoDetectIn,
    CalibrationIn,
    CalibrationOut,
    RaceCreate,
    RaceOut,
    RacePatch,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/races", tags=["races"])

# How long DELETE waits for the pipeline to finish its current frame and OCR
_STOP_TIMEOUT_S = 30.0


def _default_calibration(width: int = 1280, height: int = 720) -> dict:
    """Return sensible default calibration values for a given frame resolution.

    Defaults
    --------
    finish_line  – a vertical line at the horizontal centre of the frame,
                   spanning its full height.  This is the most common
                   placement for a side-on finish camera.
    roi_polygon  – the full frame rectangle.  Narrows detector search to a
                   meaningful area; replace with the actual track corridor.
    reading_zone – None (OCR will fall back to the whole detection crop).
    """
    cx = width // 2
    return {
        "finish_line": [[cx, 0], [cx, height]],
        "roi_polygon": [[0, 0], [width, 0], [width, height], [0, height]],
        "reading_zone": None,
    }


# ── Races ───────────────────────────────────────────────────────────

@router.get("", response_model=list[RaceOut])
def list_races(db: Session = Depends(get_db)):
    """Return all races ordered by creation date descending."""
    return db.query(Race).order_by(desc(Race.created_at)).all()


@router.post("", response_model=RaceOut, status_code=201)
def create_race(
    body: RaceCreate,
    db: Session = Depends(get_db),
    width: int = Query(1280, ge=160, le=7680, description="Camera frame width for default calibration"),
    height: int = Query(720, ge=90, le=4320, description="Camera frame height for default calibration"),
):
    """Create a race and pre-populate calibration with sensible defaults.

    Pass ``?width=1920&height=1080`` (or any resolution) to generate
    defaults for your actual camera.  Calibration can always be
    updated later via POST /races/{id}/calibration.
    """
    calib = _default_calibration(width, height)
    race = Race(
        name=body.name,
        finish_line=calib["finish_line"],
        roi_polygon=calib["roi_polygon"],
        reading_zone=calib["reading_zone"],
        calibration_size=[width, height],
    )
    db.add(race)
    db.flush()  # assigns the id
    audit(db, race.id, "create_race", {"name": race.name, "width": width, "height": height})
    db.commit()
    db.refresh(race)
    return race


@router.get("/{race_id}", response_model=RaceOut)
def get_race(race_id: str, db: Session = Depends(get_db)):
    return get_race_or_404(db, race_id)


@router.patch("/{race_id}", response_model=RaceOut)
def patch_race(race_id: str, body: RacePatch, db: Session = Depends(get_db)):
    """Rename a race and/or point it at another video on the server."""
    race = get_race_or_404(db, race_id)
    if body.video_path is not None:
        video = find_video(body.video_path)
        if video is None:
            raise HTTPException(422, f"Video file not found on server: {body.video_path!r}")
        if video != race.video_path:
            audit(db, race_id, "set_video", {"video_old": race.video_path, "video_new": video})
            race.video_path = video
    if body.name is not None and body.name != race.name:
        audit(db, race_id, "rename_race", {"name_old": race.name, "name_new": body.name})
        race.name = body.name
    db.commit()
    return race


@router.delete("/{race_id}", status_code=204)
def delete_race(race_id: str, db: Session = Depends(get_db)):
    """Delete a race: its rows, its uploads and all saved evidence images.

    An upload that another race uses as its video stays until that race is deleted.
    """
    from app.core.pipeline import remove_pipeline, stop_pipeline

    race = get_race_or_404(db, race_id)
    # The pipeline inserts arrivals from its own thread.  Deleting under it would
    # hit the foreign key, or leave a thread writing files for a race that is gone.
    if not stop_pipeline(race_id, wait=_STOP_TIMEOUT_S):
        raise HTTPException(409, "Processing is still stopping – try again in a moment")
    remove_pipeline(race_id)

    # Arrivals written after this session loaded the race must be cascaded too
    db.expire_all()
    name, video_path = race.name, race.video_path
    db.delete(race)
    db.commit()
    # The audit rows go with the race, so this line is the only record of it
    logger.info("Race deleted  id=%s  name=%r", race_id, name)
    manager.race_deleted(race_id)

    in_use = {Path(p).resolve() for (p,) in db.query(Race.video_path).filter(Race.video_path.is_not(None))}
    _delete_race_folder(race_dir(race_id), in_use)
    if video_path:
        _delete_kept_upload(db, Path(video_path).resolve(), in_use)


def _delete_race_folder(folder: Path, in_use: set[Path]) -> None:
    folder = folder.resolve()
    keep = {p for p in in_use if folder in p.parents}
    if not keep:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            logger.warning("Could not delete everything in %s", folder)
        return

    logger.info("Keeping videos that other races use: %s", ", ".join(map(str, keep)))
    for path in sorted(folder.rglob("*"), reverse=True):  # contents before their folder
        try:
            if path.is_dir() and not path.is_symlink():
                if not any(path in p.parents for p in keep):
                    path.rmdir()
            elif path not in keep:
                path.unlink()
        except OSError as exc:
            logger.warning("Could not delete %s: %s", path, exc)


def _delete_kept_upload(db: Session, video: Path, in_use: set[Path]) -> None:
    """Delete an upload that outlived its own race once its last user is gone."""
    try:
        owner, folder, _name = video.relative_to(race_dir("").resolve()).parts
    except ValueError:
        return  # not <race>/uploads/<file> in our output folder: the user's own video
    if folder != "uploads" or video in in_use or db.get(Race, owner) is not None:
        return
    _delete_race_folder(race_dir(owner), in_use)


# ── Audit log ───────────────────────────────────────────────────────

@router.get("/{race_id}/audit", response_model=list[AuditOut])
def get_audit_log(
    race_id: str,
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """What was changed in this race, newest first."""
    get_race_or_404(db, race_id)
    return (
        db.query(AuditLog)
        .filter(AuditLog.race_id == race_id)
        .order_by(desc(AuditLog.id))
        .limit(limit)
        .all()
    )


# ── Calibration frame ───────────────────────────────────────────────

@router.get("/{race_id}/frame", response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_frame(
    race_id: str,
    t_ms: float = Query(0.0, ge=0, allow_inf_nan=False, description="Position in the video; past the end gives the last frame"),
    path: str | None = Query(None, description="Server-side video path; default: the race's last video"),
    db: Session = Depends(get_db),
):
    """One video frame as JPEG at full source resolution, for drawing calibration on.

    Decoded here because browsers can't play every camera format (iPhone HEVC .MOV).
    """
    import cv2
    from app.extractors.video.linefinder import extract_frame

    race = get_race_or_404(db, race_id)
    wanted = path or race.video_path
    if not wanted:
        raise HTTPException(404, "This race has no video yet – upload one first")
    video = find_video(wanted)
    if video is None:
        raise HTTPException(404, f"Video file not found on server: {wanted!r}")

    frame = extract_frame(video, t_ms=t_ms)
    if frame is None:
        raise HTTPException(422, "Could not read a frame from this video")
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise HTTPException(500, "Could not encode the frame")

    height, width = frame.shape[:2]
    return Response(
        jpeg.tobytes(),
        media_type="image/jpeg",
        headers={
            "X-Frame-Width": str(width),
            "X-Frame-Height": str(height),
            # Same URL, different picture once another video is uploaded
            "Cache-Control": "no-cache",
        },
    )


# ── Calibration ─────────────────────────────────────────────────────

@router.get("/{race_id}/calibration", response_model=CalibrationOut)
def get_calibration(race_id: str, db: Session = Depends(get_db)):
    return get_race_or_404(db, race_id)


@router.post("/{race_id}/calibration", response_model=CalibrationOut)
def set_calibration(race_id: str, body: CalibrationIn, db: Session = Depends(get_db)):
    race = get_race_or_404(db, race_id)

    race.roi_polygon = body.roi_polygon
    race.finish_line = body.finish_line
    race.reading_zone = body.reading_zone
    race.calibration_size = body.calibration_size
    audit(db, race_id, "set_calibration", body.model_dump())
    db.commit()
    db.refresh(race)

    return race


@router.post("/{race_id}/calibration/auto-detect", response_model=CalibrationOut)
def auto_detect_calibration(
    race_id: str,
    body: AutoDetectIn,
    db: Session = Depends(get_db),
):
    """Run LSD-based finish-line detection on a video frame and optionally save.

    Samples ``t_ms`` (or ``frame_no``) of the video, detects the best near-horizontal (or
    near-vertical) line segment, and—if ``save=True``—persists it as the race's
    ``finish_line``.
    """
    from app.extractors.video.linefinder import auto_calibrate_from_video

    race = get_race_or_404(db, race_id)

    wanted = body.video_path or race.video_path
    if not wanted:
        raise HTTPException(422, "This race has no video yet – upload one or pass video_path")
    video_path = find_video(wanted)
    if video_path is None:
        raise HTTPException(422, f"Video file not found on server: {wanted!r}")

    result = auto_calibrate_from_video(
        video_path,
        frame_no=body.frame_no,
        t_ms=body.t_ms,
        roi_xywh=tuple(body.roi_xywh) if body.roi_xywh else None,
        orientation=body.orientation,
        angle_thresh_deg=body.angle_thresh_deg,
        expected_y_frac=tuple(body.expected_y_frac) if body.expected_y_frac else None,
    )

    if result is None:
        raise HTTPException(
            422,
            "Could not detect a finish line in the specified frame. "
            "Try adjusting angle_thresh_deg, expected_y_frac, or roi_xywh.",
        )

    finish_line, size = result["finish_line"], result["frame_size"]
    # The new line is in this frame's pixels; bring the shapes it joins along
    roi_polygon = _rescale(race.roi_polygon, race.calibration_size, size)
    reading_zone = _rescale(race.reading_zone, race.calibration_size, size)

    if body.save:
        race.finish_line = finish_line
        race.roi_polygon = roi_polygon
        race.reading_zone = reading_zone
        race.calibration_size = size
        audit(db, race_id, "auto_detect_calibration", {
            "finish_line": finish_line, "video_path": video_path, "frame_no": body.frame_no,
            "t_ms": body.t_ms, "calibration_size": size,
        })
        db.commit()
        db.refresh(race)

    return CalibrationOut(
        roi_polygon=roi_polygon,
        finish_line=finish_line,
        reading_zone=reading_zone,
        calibration_size=size,
    )


def _rescale(shape: list | None, old: list | None, new: list) -> list | None:
    """Convert a shape between frame sizes; unchanged when its size is unknown."""
    if not shape or not old or list(old) == list(new):
        return shape
    return [[x * new[0] / old[0], y * new[1] / old[1]] for x, y in shape]


@router.post("/{race_id}/calibration/reset", response_model=CalibrationOut)
def reset_calibration(
    race_id: str,
    db: Session = Depends(get_db),
    width: int = Query(1280, ge=160, le=7680, description="Camera frame width"),
    height: int = Query(720, ge=90, le=4320, description="Camera frame height"),
):
    """Reset calibration to sensible defaults for the given resolution.

    Use ``?width=1920&height=1080`` to match your actual camera resolution.
    The finish line is placed at the horizontal centre; the ROI covers the
    full frame.  Adjust from there using POST /races/{id}/calibration.
    """
    race = get_race_or_404(db, race_id)
    calib = _default_calibration(width, height)
    race.finish_line = calib["finish_line"]
    race.roi_polygon = calib["roi_polygon"]
    race.reading_zone = calib["reading_zone"]
    race.calibration_size = [width, height]
    audit(db, race_id, "reset_calibration", {"width": width, "height": height})
    db.commit()
    db.refresh(race)
    return race
