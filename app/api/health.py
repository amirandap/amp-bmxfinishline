"""Liveness and readiness checks."""

from __future__ import annotations

import logging
from importlib.util import find_spec

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_config
from app.models import get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

_OCR_MODULES = {"easyocr": "easyocr", "paddleocr": "paddleocr", "tesseract": "pytesseract"}


class ReadyOut(BaseModel):
    status: str  # ok | degraded (can't process video) | unavailable (no database)
    database: str  # ok | unavailable
    detector: str  # ok | missing
    ocr_engine: str  # the configured engine, with " (not installed)" when it isn't


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/health/ready", response_model=ReadyOut, responses={503: {"model": ReadyOut}})
def ready(response: Response, db: Session = Depends(get_db)):
    """Can this installation process a race?  Looks packages up without importing them."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.error("Database check failed: %s", exc)
        database = "unavailable"
        response.status_code = 503
    else:
        database = "ok"

    engine = get_config().ocr.engine
    has_detector = find_spec("onnxruntime") is not None
    has_engine = find_spec(_OCR_MODULES.get(engine, engine)) is not None
    if database != "ok":
        status = "unavailable"
    else:
        status = "ok" if has_detector and has_engine else "degraded"
    return ReadyOut(
        status=status,
        database=database,
        detector="ok" if has_detector else "missing",
        ocr_engine=engine if has_engine else f"{engine} (not installed)",
    )
