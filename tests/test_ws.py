"""Live log WebSocket."""

from __future__ import annotations

import asyncio
import threading

import pytest
from starlette.websockets import WebSocketDisconnect

from app.api import ws as ws_module
from app.api.ws import _ConnectionManager, manager
from app.core import pipeline
from app.core.pipeline import PipelineStatus

STATUS_KEYS = {
    "type", "state", "frames_processed", "total_frames", "arrivals_detected", "error", "camera_moved",
}


@pytest.fixture
def race_id(client):
    return client.post("/races", json={"name": "WS"}).json()["id"]


def test_status_on_connect_without_a_pipeline(client, race_id):
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        first = ws.receive_json()
        assert first.keys() == STATUS_KEYS
        assert first["type"] == "status" and first["state"] == "idle"
        ws.send_text("ping")
        assert ws.receive_text() == "pong"


def test_status_on_connect_with_a_pipeline(client, race_id, monkeypatch):
    pipe = pipeline.ProcessingPipeline(race_id, None)
    pipe._status = PipelineStatus(state="running", frames_processed=7, total_frames=90)
    monkeypatch.setitem(pipeline._pipelines, race_id, pipe)
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        first = ws.receive_json()
        assert first.keys() == STATUS_KEYS
        assert (first["state"], first["frames_processed"], first["total_frames"]) == ("running", 7, 90)


def _broadcast_from_a_thread(race_id, message):
    t = threading.Thread(target=manager.broadcast_sync, args=(race_id, message))
    t.start()
    t.join(5)


def test_broadcast_from_another_thread_arrives(client, race_id):
    # The pipeline is a plain thread without an event loop: nothing it sent ever arrived
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        ws.receive_json()
        for n in range(3):
            _broadcast_from_a_thread(race_id, {"type": "arrival", "n": n})
        ws.send_text("ping")  # an answer in any case, so that a failure doesn't hang
        got = [ws.receive_text() for _ in range(4)]
        assert [m for m in got if m != "pong"] == [f'{{"type":"arrival","n":{n}}}' for n in range(3)]


def test_loop_is_captured_on_connect(client, race_id):
    manager.unbind_loop()  # as if the app had been started without its lifespan
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        ws.receive_json()
        _broadcast_from_a_thread(race_id, {"type": "error", "message": "x"})
        ws.send_text("ping")
        assert {ws.receive_text(), ws.receive_text()} == {"pong", '{"type":"error","message":"x"}'}


def test_only_watchers_of_the_race_get_it(client, race_id):
    other = client.post("/races", json={"name": "Other"}).json()["id"]
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        ws.receive_json()
        _broadcast_from_a_thread(other, {"type": "arrival"})
        ws.send_text("ping")
        assert ws.receive_text() == "pong"


def test_unknown_race(client):
    with client.websocket_connect("/races/nope/ws/log") as ws:
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4404


def test_deleting_a_race_sends_its_watchers_away(client, race_id):
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        ws.receive_json()
        assert client.delete(f"/races/{race_id}").status_code == 204
        ws.send_text("ping")  # an answer in any case, so that a failure doesn't hang
        with pytest.raises(WebSocketDisconnect) as e:
            while ws.receive_text() == "pong":
                ws.send_text("ping")
        assert e.value.code == 4404


def test_open_sockets_do_not_hold_database_connections(client, race_id):
    from app.models import get_engine
    with client.websocket_connect(f"/races/{race_id}/ws/log") as ws:
        ws.receive_json()
        assert get_engine().pool.checkedout() == 0


def test_broadcast_without_loop_or_clients_is_a_no_op():
    m = _ConnectionManager()
    m.broadcast_sync("race", {"type": "status"})


def test_client_that_cannot_keep_up_is_disconnected(monkeypatch):
    # It was only taken off the list: the browser kept an open socket that stayed silent
    monkeypatch.setattr(ws_module, "_SEND_TIMEOUT_S", 0.05)

    class Stuck:
        closed_with = None

        async def accept(self):
            pass

        async def send_json(self, data):
            await asyncio.sleep(10)

        async def close(self, code):
            self.closed_with = code

    async def scenario():
        connections, client = _ConnectionManager(), Stuck()
        await connections.connect("r", client)
        await connections.broadcast("r", {"type": "status"})
        await asyncio.sleep(0.01)
        return client.closed_with, connections._connections
    assert asyncio.run(scenario()) == (1013, {})
