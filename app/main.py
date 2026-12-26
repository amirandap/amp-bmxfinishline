"""FastAPI application entry-point."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.models import init_db
from app.api.common import PROJECT_ROOT
from app.api.races import router as races_router
from app.api.processing import router as processing_router
from app.api.arrivals import router as arrivals_router
from app.api.export import router as export_router
from app.api.upload import router as upload_router
from app.api.photos import router as photos_router
from app.api.ws import manager as ws_manager, router as ws_router
from app.api.feedback import router as feedback_router
from app.api.frontend import FRONTEND_DIST, router as frontend_router
from app.api.health import router as health_router
from app.core.pipeline import stop_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)

# Long enough for a pipeline to finish the frame and the OCR it is working on
_SHUTDOWN_WAIT_S = 10.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Pipeline threads push WebSocket messages through this loop
    ws_manager.bind_loop(asyncio.get_running_loop())
    yield
    # In a thread: a stopping pipeline may still be waiting for this loop
    await asyncio.to_thread(stop_all, wait=_SHUTDOWN_WAIT_S)
    ws_manager.unbind_loop()


app = FastAPI(
    title="Grassroot Finishline Backend",
    version="1.0.0",
    description=(
        "Bicycle race finish-line detection with OCR bib reading.\n\n"
        "**Backend** runs on port 8000 (pure API + WebSocket).\n"
        "**Frontend** is served from `/` (built Vite SPA) or separately via "
        "`npm run dev` on port 5173 during development."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's own handler echoes the rejected input, and crashes when that is NaN
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse({"detail": jsonable_encoder(errors)}, status_code=422)


# ── CORS ────────────────────────────────────────────────────────────

def cors_settings() -> dict:
    """CORS options from the environment.

    FINISHLINE_CORS_ORIGINS       comma-separated origins that may call the API
    FINISHLINE_CORS_ORIGIN_REGEX  pattern for more origins
    FINISHLINE_CORS_CREDENTIALS   true/false: let those origins send cookies

    With none of them set, any port on localhost may call the API, for the Vite dev
    server.  Naming origins turns that off, so a deployment allows only what it lists.
    """
    raw_origins = os.getenv("FINISHLINE_CORS_ORIGINS", "").strip()
    origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    regex = os.getenv("FINISHLINE_CORS_ORIGIN_REGEX", "").strip() or None
    if not origins and not regex:
        regex = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"

    credentials = os.getenv("FINISHLINE_CORS_CREDENTIALS", "true").strip().lower() in ("1", "true", "yes", "on")
    return {
        "allow_origins": origins,
        "allow_origin_regex": regex,
        # "*" with credentials would let every website act as the logged-in user
        "allow_credentials": credentials and "*" not in origins,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "expose_headers": ["X-Frame-Width", "X-Frame-Height", "Content-Disposition"],
    }


app.add_middleware(CORSMiddleware, **cors_settings())

# ── Static files ────────────────────────────────────────────────────
# The Vite build.  Mounted even when it doesn't exist yet, so that building it
# doesn't need a restart; config_checked skips the error for a missing folder.
_static = StaticFiles(directory=FRONTEND_DIST, html=True, check_dir=False)
_static.config_checked = True
app.mount("/static", _static, name="static")

# Local video files for the calibration tool (omitted when the folder is absent)
_videos_dir = PROJECT_ROOT / "videos"
if _videos_dir.is_dir():
    app.mount("/videos", StaticFiles(directory=_videos_dir), name="videos")

# ── API routers ──────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(races_router)
app.include_router(processing_router)
app.include_router(arrivals_router)
app.include_router(export_router)
app.include_router(upload_router)
app.include_router(photos_router)
app.include_router(ws_router)
app.include_router(feedback_router)
app.include_router(frontend_router)
