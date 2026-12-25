"""YOLOX object detector, run with ONNX Runtime.

Model and weights: https://github.com/Megvii-BaseDetection/YOLOX (Apache License 2.0).
The weights are not part of this repository; they are downloaded once, when first needed.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

logger = logging.getLogger(__name__)

_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{name}.onnx"
# Published weights and their SHA-256, smallest and fastest first
WEIGHTS = {
    "yolox_tiny": "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    "yolox_s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    "yolox_m": "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
    "yolox_l": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
    "yolox_x": "c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55",
}
_STRIDES = (8, 16, 32)
_PADDING = 114  # the grey YOLOX was trained with


def find_weights(model: str, folder: str | Path) -> Path:
    """Path of the weights for a name in WEIGHTS (downloaded if needed) or for an .onnx file."""
    if model not in WEIGHTS:
        path = Path(model).expanduser()
        if path.suffix.lower() == ".onnx" and path.is_file():
            return path
        raise ValueError(
            f"Unknown detection model {model!r}. Set yolo.model to one of "
            f"{', '.join(WEIGHTS)}, or to the path of a YOLOX .onnx file."
        )
    path = Path(folder) / f"{model}.onnx"
    if not path.is_file():
        _download(_URL.format(name=model), WEIGHTS[model], path)
    return path


def _download(url: str, sha256: str, path: Path) -> None:
    logger.info("Downloading %s", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    # Under another name until it is complete: the next start must not find half a file
    fd, partial = tempfile.mkstemp(prefix=path.name, suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("the file is not the expected one (wrong checksum)")
        os.chmod(partial, 0o644)
        os.replace(partial, path)
    except Exception as e:
        raise RuntimeError(
            f"Could not download the detection model: {e}. Download {url} yourself and save it as {path}."
        ) from e
    finally:
        Path(partial).unlink(missing_ok=True)


def _any_size(path: Path) -> bytes:
    """The network accepts any multiple of 32, but the published files name one fixed size."""
    model = onnx.load(str(path))
    shape = model.graph.input[0].type.tensor_type.shape.dim
    shape[2].dim_param, shape[3].dim_param = "height", "width"
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_param = "boxes"
    del model.graph.value_info[:]
    return model.SerializeToString()


def _providers(device: str) -> list:
    """ONNX Runtime providers for "" (automatic), "cpu", "cuda" or "cuda:1"."""
    kind, _, number = device.lower().partition(":")
    if kind.isdigit():
        kind, number = "cuda", kind
    if kind not in ("", "cpu", "cuda"):
        raise ValueError(f"Unknown yolo.device {device!r}. Use cpu, cuda or cuda:<number>.")
    has_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    if kind == "cuda" and not has_gpu:
        raise ValueError(
            f"yolo.device is {device!r}, but this ONNX Runtime has no CUDA support. "
            "Install onnxruntime-gpu instead of onnxruntime."
        )
    gpu = [("CUDAExecutionProvider", {"device_id": int(number or 0)})] if has_gpu and kind != "cpu" else []
    return [*gpu, "CPUExecutionProvider"]


class Yolox:
    def __init__(self, weights: Path, device: str = ""):
        options = ort.SessionOptions()
        # By default its threads keep the CPU busy while they wait for the next frame,
        # which starves the OCR running at the same time
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(_any_size(weights), options, providers=_providers(device))
        self._input = self._session.get_inputs()[0].name
        self._grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def device(self) -> str:
        return "cuda" if "CUDAExecutionProvider" in self._session.get_providers() else "cpu"

    def detect(
        self, image: np.ndarray, size: int, classes: list[int], confidence: float, iou: float,
    ) -> np.ndarray:
        """One row per object in a BGR image: x1, y1, x2, y2, score, class.

        *size* is the longer side of the picture the network sees.  Boxes of one class
        that overlap by more than *iou* count as the same object.
        """
        height, width = image.shape[:2]
        scale = _round_up(size) / max(height, width)
        scaled_w, scaled_h = max(1, round(width * scale)), max(1, round(height * scale))
        shape = (_round_up(scaled_h), _round_up(scaled_w))
        canvas = np.full((*shape, 3), _PADDING, np.float32)
        canvas[:scaled_h, :scaled_w] = cv2.resize(image, (scaled_w, scaled_h))
        output = self._session.run(None, {self._input: canvas.transpose(2, 0, 1)[None]})[0][0]

        scores = output[:, 4:5] * output[:, [5 + c for c in classes]]
        rows, columns = np.nonzero(scores >= confidence)
        if not len(rows):
            return np.empty((0, 6))
        cells, strides = self._grid(shape)
        cells, strides, output = cells[rows], strides[rows], output[rows]
        centres = (output[:, :2] + cells) * strides
        sizes = np.exp(output[:, 2:4]) * strides
        corners = np.concatenate([centres - sizes / 2, sizes], axis=1) / scale  # x, y, width, height
        scores, kinds = scores[rows, columns], np.array(classes)[columns]
        kept = np.asarray(
            cv2.dnn.NMSBoxesBatched(corners.tolist(), scores.tolist(), kinds.tolist(), confidence, iou),
            dtype=int,
        ).reshape(-1)
        boxes = np.concatenate([corners[:, :2], corners[:, :2] + corners[:, 2:]], axis=1)
        boxes = np.clip(boxes, 0, [width, height, width, height])
        return np.column_stack([boxes, scores, kinds])[kept]

    def _grid(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Position and size of the picture cell behind each row of the output."""
        if shape not in self._grids:
            cells, strides = [], []
            for stride in _STRIDES:
                y, x = np.mgrid[:shape[0] // stride, :shape[1] // stride]
                cells.append(np.stack([x.ravel(), y.ravel()], axis=1))
                strides.append(np.full((x.size, 1), stride))
            self._grids[shape] = np.concatenate(cells), np.concatenate(strides)
        return self._grids[shape]


def _round_up(size: int) -> int:
    return -(-size // 32) * 32
