"""Processing control endpoints."""

from __future__ import annotations

import os
import shutil
import threading
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.api.common import audit, find_video, get_race_or_404, race_dir
from app.api.feedback import delete_file, drop_feedback_rows
from app.api.ws import manager
from app.models import get_db, get_session_factory
from app.models.tables import Arrival
from app.schemas import ProcessStartIn, ProcessStatusOut
from app.extractors.video.linefinder import extract_frame
from app.core.pipeline import get_pipeline, start_pipeline, stop_pipeline

router = APIRouter(prefix="/races/{race_id}/process", tags=["processing"])

_STREAM_SCHEMES = ("rtmp", "rtmps", "rtsp", "http", "https", "srt")

# Held from the "is it running?" check until the new run has started, so that two
# clicks on Start can't begin two runs.
_start_lock = threading.Lock()


def _check_stream_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        valid = parts.scheme.lower() in _STREAM_SCHEMES and bool(parts.netloc)
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(422, f"Not a stream URL. Use one of: {', '.join(s + '://' for s in _STREAM_SCHEMES)}")
    return url


def _check_photo_folder(race_id: str, path: str) -> str:
    """Only folders uploaded to this race: a run must not read pictures from elsewhere."""
    uploads = (race_dir(race_id) / "uploads").resolve()
    folder = Path(path).resolve()
    if folder.parent != uploads or not folder.is_dir():
        raise HTTPException(422, "Upload the photos to this race first")
    return str(folder)


def _clear_previous_run(db: Session, race_id: str) -> tuple[int, list[str]]:
    """Delete what earlier runs found, keep everything a person had a hand in.

    Returns how many rows went and the evidence nothing refers to anymore.  Only the
    rows change here, uncommitted; the files are for the caller to delete later.
    """
    rows = db.query(Arrival).filter(Arrival.race_id == race_id, Arrival.status != "MERGED").all()
    # Not by status alone: a corrected plate can be sent back to review
    detected = [
        a for a in rows
        if not a.edited and a.status != "MANUAL_OK" and a.track_id is not None
    ]
    evidence = drop_feedback_rows(db, [a.id for a in detected])
    for arrival in detected:
        db.delete(arrival)
    # The kept rows' place among the old detections means nothing to the new ones;
    # without an auto_position they are slotted in by timestamp.
    gone = {a.id for a in detected}
    for arrival in rows:
        if arrival.id not in gone:
            arrival.auto_position = None
    db.flush()
    in_use = {d for (d,) in db.query(Arrival.burst_dir).filter(Arrival.race_id == race_id)}
    return len(detected), evidence + [d for d in {a.burst_dir for a in detected} if d and d not in in_use]


def _replace_previous_run(db: Session, race_id: str) -> None:
    """Drop the earlier results, called by the new run once it has read its first picture.

    Until then a wrong stream address or a detector that won't load leaves them alone.
    The caller commits; files go, and browsers hear of it, only when that has worked.
    """
    count, evidence = _clear_previous_run(db, race_id)
    audit(db, race_id, "clear_arrivals", {"arrivals_deleted": count})

    def committed(_session: Session) -> None:
        for path in evidence:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                delete_file(path)
        manager.broadcast_sync(race_id, {"type": "arrivals"})

    event.listen(db, "after_commit", committed, once=True)


def _check_can_run(input_type: str, source: str) -> None:
    """Refuse at once what the run could only report later."""
    if input_type == "photos":
        return
    if find_spec("onnxruntime") is None:
        raise HTTPException(503, "The rider detector (onnxruntime) isn't installed, so nothing was deleted")
    if input_type == "file" and extract_frame(source) is None:
        raise HTTPException(422, "Could not read this video, so nothing was deleted")


@router.post("/start", response_model=ProcessStatusOut)
def process_start(race_id: str, body: ProcessStartIn, db: Session = Depends(get_db)):
    race = get_race_or_404(db, race_id)
    if body.input_type != "photos" and not (race.finish_line and race.roi_polygon):
        raise HTTPException(400, "Calibration must be set before processing")

    if body.input_type == "photos":
        source = _check_photo_folder(race_id, body.input)
    elif body.input_type == "file":
        source = find_video(body.input)
        if source is None:
            raise HTTPException(422, f"Video file not found on server: {body.input!r}")
    else:
        source = _check_stream_url(body.input)
    options = body.options.model_dump(exclude_none=True) if body.options else {}
    if options.get("reset"):
        _check_can_run(body.input_type, source)

    with _start_lock:
        running = get_pipeline(race_id)
        if running and running.status.state in ("running", "stopping"):
            raise HTTPException(409, "Pipeline already running for this race")

        detail = {"input_type": body.input_type, "input": source, "options": options}
        if body.input_type == "file":
            race.video_path = source
        audit(db, race_id, "process_start", detail)
        # Find database problems before there is a run to call back
        db.flush()

        # Committed only once the run has started: an exception here rolls it all back.
        # The run needs nothing from this transaction.
        on_ready = (lambda run_db: _replace_previous_run(run_db, race_id)) if options.get("reset") else None
        try:
            pipe = start_pipeline(
                race_id, get_session_factory(), body.input_type, source, options, on_ready=on_ready,
            )
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        try:
            db.commit()
        except Exception:
            stop_pipeline(race_id)
            raise

    return pipe.status.as_dict()


@router.post("/stop", response_model=ProcessStatusOut)
def process_stop(race_id: str, db: Session = Depends(get_db)):
    pipe = get_pipeline(race_id)
    if not pipe:
        raise HTTPException(404, "No pipeline for this race")
    was_running = pipe.status.state == "running"
    stop_pipeline(race_id)
    if was_running:
        audit(db, race_id, "process_stop", {"frames_processed": pipe.status.frames_processed})
        db.commit()
    return pipe.status.as_dict()


@router.get("/status", response_model=ProcessStatusOut)
def process_status(race_id: str, db: Session = Depends(get_db)):
    pipe = get_pipeline(race_id)
    if pipe:
        return pipe.status.as_dict()
    get_race_or_404(db, race_id)
    return ProcessStatusOut(state="idle")
