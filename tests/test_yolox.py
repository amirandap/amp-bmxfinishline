"""YOLOX: finding the weights, preparing the picture and reading the network's output."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from app.extractors.video import yolox
from app.extractors.video.yolox import Yolox, find_weights

PERSON, BICYCLE, CAR = 0, 1, 2


# ── Weights ────────────────────────────────────────────────────────

def test_weights_are_downloaded_once(tmp_path, monkeypatch):
    urls = []
    monkeypatch.setitem(yolox.WEIGHTS, "yolox_s", hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr(yolox.urllib.request, "urlopen", lambda url, timeout: urls.append(url) or io.BytesIO(b"weights"))
    for _ in range(2):
        path = find_weights("yolox_s", tmp_path / "models")
        assert path.read_bytes() == b"weights"
    assert len(urls) == 1 and urls[0].endswith("/yolox_s.onnx")


@pytest.mark.parametrize("response", [io.BytesIO(b"something else"), OSError("no internet")])
def test_failed_download_leaves_nothing_behind(tmp_path, monkeypatch, response):
    def urlopen(url, timeout):
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(yolox.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="yourself and save it as"):
        find_weights("yolox_s", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_own_file_and_unknown_model(tmp_path):
    own = tmp_path / "bmx.onnx"
    own.write_bytes(b"")
    assert find_weights(str(own), tmp_path) == own
    for name in ("yolov8n.pt", str(tmp_path / "missing.onnx")):
        with pytest.raises(ValueError, match="yolox_tiny, yolox_s"):
            find_weights(name, tmp_path)


# ── Session ────────────────────────────────────────────────────────

def test_published_models_take_any_size(tmp_path):
    # Their files name one fixed size; ONNX Runtime refuses all others
    pixels = helper.make_node("Reshape", ["images", "shape"], ["output"])
    graph = helper.make_graph(
        [pixels], "g",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 64 * 64, 3])],
        [helper.make_tensor("shape", TensorProto.INT64, [3], [1, -1, 3])],
    )
    path = tmp_path / "fixed.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    session = Yolox(path, "cpu")._session
    for height, width in ((64, 64), (32, 96)):
        output, = session.run(None, {"images": np.zeros((1, 3, height, width), np.float32)})
        assert output.shape == (1, height * width, 3)


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "0"])
def test_missing_gpu_is_an_error(monkeypatch, device):
    monkeypatch.setattr(yolox.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="onnxruntime-gpu"):
        yolox._providers(device)


def test_device(monkeypatch):
    monkeypatch.setattr(
        yolox.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert yolox._providers("cpu") == ["CPUExecutionProvider"]
    assert yolox._providers("")[0] == ("CUDAExecutionProvider", {"device_id": 0})
    assert yolox._providers("cuda:1")[0] == ("CUDAExecutionProvider", {"device_id": 1})
    with pytest.raises(ValueError, match="yolo.device"):
        yolox._providers("tpu")


# ── Detection ──────────────────────────────────────────────────────

class FakeSession:
    """A network that sees the given (cell x, cell y, class, score, width, height) on the 8 px grid."""

    def __init__(self, objects):
        self.objects = objects

    def run(self, _names, inputs):
        self.picture = inputs["images"]
        _, _, height, width = self.picture.shape
        output = np.zeros((sum((height // s) * (width // s) for s in (8, 16, 32)), 85), np.float32)
        for x, y, kind, score, w, h in self.objects:
            row = output[y * (width // 8) + x]
            row[:4] = 0.5, 0.5, np.log(w / 8), np.log(h / 8)
            row[4], row[5 + kind] = 1.0, score
        return [output[None]]


def detect(objects, shape=(320, 640), size=640, classes=(0, 1), confidence=0.1):
    model = Yolox.__new__(Yolox)
    model._session, model._input, model._grids = FakeSession(objects), "images", {}
    image = np.zeros((*shape, 3), np.uint8)
    image[:] = (10, 20, 30)
    return model.detect(image, size, list(classes), confidence, 0.45), model._session.picture


def test_picture_keeps_its_shape_and_colours():
    _, picture = detect([], shape=(360, 1280), size=640)
    assert picture.shape == (1, 3, 192, 640)  # 180 rows, rounded up to a multiple of 32
    assert picture[0, :, 0, 0].tolist() == [10, 20, 30]  # BGR, not scaled to 0..1
    assert (picture[0, :, 180:] == 114).all()


def test_boxes_are_in_pixels_of_the_original():
    found, _ = detect([(40, 20, BICYCLE, 0.8, 80, 40)], shape=(640, 1280), size=640)
    # Middle of cell (40, 20) is (324, 164) in the network's picture, which is half as large
    assert found == pytest.approx(np.array([[568, 288, 728, 368, 0.8, BICYCLE]]), abs=1e-3)


def test_only_wanted_classes_above_the_threshold():
    objects = [(10, 10, PERSON, 0.5, 30, 60), (30, 10, CAR, 0.9, 30, 60), (50, 10, PERSON, 0.05, 30, 60)]
    found, _ = detect(objects)
    assert found[:, 4:].tolist() == [[0.5, PERSON]]


def test_same_object_counts_once_but_rider_and_bicycle_twice():
    objects = [(20, 20, PERSON, 0.9, 80, 80), (21, 20, PERSON, 0.7, 80, 80), (20, 21, BICYCLE, 0.6, 80, 80)]
    found, _ = detect(objects)
    assert sorted(found[:, 5]) == [PERSON, BICYCLE] and max(found[:, 4]) == pytest.approx(0.9)


def test_boxes_end_at_the_edge_of_the_picture():
    found, _ = detect([(0, 0, PERSON, 0.9, 100, 100)])
    assert found[0, :2].tolist() == [0, 0]
