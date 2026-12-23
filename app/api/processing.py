"""Processing control endpoints."""

from __future__ import annotations

import shutil
import threading
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.common import audit, find_video, get_race_or_404
from app.api.feedback import drop_feedback
from app.models import get_db, get_session_factory
from app.models.tables import Arrival
from app.schemas import ProcessStartIn, ProcessStatusOut
from app.core.pipeline import get_pipeline, start_pipeline, stop_pipeline

router = APIRouter(prefix="/races/{race_id}/process", tags=["processing"])

_STREAM_SCHEMES = ("rtmp", "rtmps", "rtsp", "http", "https", "srt")

# Held from the "is it running?" check until the new run has started, so that two
# clicks on Start can't wipe the arrivals of the run the first one began.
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


def _clear_previous_run(db: Session, race_id: str) -> tuple[int, set[str]]:
    """Delete what earlier runs found, keep what a person confirmed.

    Returns how many rows went and the evidence folders nothing refers to anymore.
    The caller commits and then removes those.
    """
    detected = (
        db.query(Arrival)
        .filter(Arrival.race_id == race_id, Arrival.status.in_(("AUTO_OK", "NEEDS_REVIEW")))
        .all()
    )
    drop_feedback(db, [a.id for a in detected])
    for arrival in detected:
        db.delete(arrival)
    # The kept rows' place among the old detections means nothing to the new ones;
    # without an auto_position they are slotted in by timestamp.
    db.query(Arrival).filter(Arrival.race_id == race_id, Arrival.status == "MANUAL_OK").update(
        {"auto_position": None}, synchronize_session="fetch",
    )
    db.flush()
    in_use = {d for (d,) in db.query(Arrival.burst_dir).filter(Arrival.race_id == race_id)}
    return len(detected), {a.burst_dir for a in detected if a.burst_dir} - in_use


@router.post("/start", response_model=ProcessStatusOut)
def process_start(race_id: str, body: ProcessStartIn, db: Session = Depends(get_db)):
    race = get_race_or_404(db, race_id)
    if not race.finish_line or not race.roi_polygon:
        raise HTTPException(400, "Calibration must be set before processing")

    if body.input_type == "file":
        source = find_video(body.input)
        if source is None:
            raise HTTPException(422, f"Video file not found on server: {body.input!r}")
    else:
        source = _check_stream_url(body.input)
    options = body.options.model_dump(exclude_none=True) if body.options else {}

    with _start_lock:
        running = get_pipeline(race_id)
        if running and running.status.state in ("running", "stopping"):
            raise HTTPException(409, "Pipeline already running for this race")

        detail = {"input_type": body.input_type, "input": source, "options": options}
        old_evidence: set[str] = set()
        if options.get("reset"):
            detail["arrivals_deleted"], old_evidence = _clear_previous_run(db, race_id)
        if body.input_type == "file":
            race.video_path = source
        audit(db, race_id, "process_start", detail)
        # Before the thread starts: it reads this race through its own session
        db.commit()
        for folder in old_evidence:
            shutil.rmtree(folder, ignore_errors=True)

        try:
            pipe = start_pipeline(race_id, get_session_factory(), body.input_type, source, options)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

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
