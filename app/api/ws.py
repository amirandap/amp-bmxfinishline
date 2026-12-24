"""WebSocket connection manager for live pipeline log streaming."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.models import get_db
from app.models.tables import Race

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])

HEARTBEAT_SECONDS = 30.0
# A client that can't take a message for this long is dropped
_SEND_TIMEOUT_S = 10.0
RACE_NOT_FOUND = 4404
TRY_AGAIN = 1013


class _ConnectionManager:
    """Maintains active WebSocket connections keyed by race_id."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing: set[asyncio.Task] = set()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Set the event loop that serves the connections (called at app startup)."""
        self._loop = loop

    def unbind_loop(self) -> None:
        self._loop = None

    async def connect(self, race_id: str, ws: WebSocket) -> None:
        await ws.accept()
        # Sockets can only be written to from their own loop; this also covers an
        # app that was started without its lifespan.
        self._loop = asyncio.get_running_loop()
        self._connections.setdefault(race_id, []).append(ws)
        logger.info("WS connected  race=%s  total=%d", race_id, len(self._connections[race_id]))

    def disconnect(self, race_id: str, ws: WebSocket) -> None:
        conns = self._connections.get(race_id, [])
        if ws in conns:
            conns.remove(ws)
        if not conns:
            self._connections.pop(race_id, None)
        logger.info("WS disconnected  race=%s  remaining=%d", race_id, len(conns))

    async def broadcast(self, race_id: str, data: dict[str, Any]) -> None:
        """Broadcast *data* as JSON to all clients watching *race_id*."""
        async def send(ws: WebSocket) -> None:
            try:
                await asyncio.wait_for(ws.send_json(data), _SEND_TIMEOUT_S)
            except Exception:
                self.disconnect(race_id, ws)
                # Otherwise the browser keeps an open socket that stays silent for good.
                # Not awaited: the closing handshake of a dead connection takes a while.
                task = asyncio.create_task(self._close(ws))
                self._closing.add(task)
                task.add_done_callback(self._closing.discard)

        await asyncio.gather(*(send(ws) for ws in list(self._connections.get(race_id, []))))

    @staticmethod
    async def _close(ws: WebSocket, code: int = TRY_AGAIN) -> None:
        try:
            await ws.close(code=code)
        except Exception:
            pass  # already gone

    def broadcast_sync(self, race_id: str, data: dict[str, Any]) -> None:
        """Thread-safe broadcast: schedule coroutine on the server's event loop.

        Called from the pipeline background threads (non-async context).
        """
        loop = self._loop
        if loop is None or loop.is_closed() or race_id not in self._connections:
            return
        coro = self.broadcast(race_id, data)
        self._schedule(coro, loop)

    def race_deleted(self, race_id: str) -> None:
        """Thread-safe: send everybody who watches this race away."""
        loop = self._loop
        if loop is None or loop.is_closed() or race_id not in self._connections:
            return

        async def close_all() -> None:
            await asyncio.gather(*(
                self._close(ws, RACE_NOT_FOUND) for ws in list(self._connections.get(race_id, []))
            ))

        self._schedule(close_all(), loop)

    @staticmethod
    def _schedule(coro: Coroutine, loop: asyncio.AbstractEventLoop) -> None:
        try:
            asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError:  # the loop closed in the meantime
            coro.close()


# Singleton used across the application
manager = _ConnectionManager()


def _status_message(race_id: str) -> dict[str, Any]:
    from app.core.pipeline import PipelineStatus, get_pipeline
    pipe = get_pipeline(race_id)
    status = pipe.status if pipe else PipelineStatus()
    return {"type": "status", **status.as_dict()}


# ── WebSocket endpoint ─────────────────────────────────────────────

@router.websocket("/races/{race_id}/ws/log")
async def ws_log(race_id: str, websocket: WebSocket, db: Session = Depends(get_db)) -> None:
    """Stream pipeline events to the browser in real time.

    Message types
    -------------
    status    – sent on connect, on every state change and about once a second while running
                ``{state, frames_processed, total_frames, arrivals_detected, error, camera_moved}``
    arrival   – a new arrival, sent again with the same id once its plate has been read
                ``{arrival: {...}, id, bib, confidence, position, timestamp_ms, status}``
    arrivals  – the list changed as a whole (a new run replaced the old results); fetch it again
    error     – pipeline error ``{message}``

    The socket is closed with code 4404 when the race doesn't exist or is deleted.
    """
    exists = await run_in_threadpool(lambda: db.get(Race, race_id) is not None)
    # The dependency lives as long as the socket; don't hold a pooled connection all day
    await run_in_threadpool(db.close)
    if not exists:
        await websocket.accept()
        await websocket.close(code=RACE_NOT_FOUND, reason="Race not found")
        return

    await manager.connect(race_id, websocket)
    try:
        await websocket.send_json(_status_message(race_id))

        # Keep connection alive; the pipeline pushes events via manager
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=HEARTBEAT_SECONDS)
                if msg == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                await websocket.send_json(_status_message(race_id))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WS error race=%s: %s", race_id, exc)
    finally:
        manager.disconnect(race_id, websocket)
