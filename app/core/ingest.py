"""Frame source abstraction – video file & live stream via FFmpeg."""

from __future__ import annotations

import abc
import json
import logging
import subprocess
import threading
from collections import deque
from collections.abc import Generator
from typing import Any

import cv2
import numpy as np

from app.config import RtmpConfig
from app.core.types import Detection

logger = logging.getLogger(__name__)

# How long ffprobe may take to describe a stream before the configured size is used
_PROBE_TIMEOUT_S = 20.0


class Frame:
    """Container for a single video frame with timestamp."""

    __slots__ = ("image", "timestamp_ms", "index", "detections")

    def __init__(
        self,
        image: np.ndarray,
        timestamp_ms: float,
        index: int,
        detections: list[Detection] | None = None,
    ):
        self.image = image
        self.timestamp_ms = timestamp_ms
        self.index = index
        # Tracked objects in this frame; None when the frame was never analysed
        self.detections = detections


class FrameSource(abc.ABC):
    """Abstract interface for frame producers."""

    @abc.abstractmethod
    def frames(self) -> Generator[Frame, None, None]:
        """Yield Frame objects sequentially."""

    @abc.abstractmethod
    def release(self) -> None:
        """Clean up resources.  Call it from the thread that reads the frames."""

    def interrupt(self) -> None:  # noqa: B027 – optional hook
        """Make a blocked ``frames()`` return soon.  Safe to call from any thread."""

    @property
    @abc.abstractmethod
    def width(self) -> int: ...

    @property
    @abc.abstractmethod
    def height(self) -> int: ...

    @property
    @abc.abstractmethod
    def fps(self) -> float: ...

    @property
    def total_frames(self) -> int | None:
        """Number of frames, or None when it isn't known (live streams)."""
        return None

    @property
    def is_live(self) -> bool:
        return False


# ── Video file source ──────────────────────────────────────────────

class FileSource(FrameSource):
    """Read frames from a local video file using OpenCV."""

    def __init__(self, path: str):
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {path}")
        self._w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps > 0 else 30.0  # False for NaN too
        count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self._total = int(count) if count > 0 else None
        logger.info("FileSource opened %s  %dx%d @ %.1f fps", path, self._w, self._h, self._fps)

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int | None:
        return self._total

    def frames(self) -> Generator[Frame, None, None]:
        idx = 0
        ts = 0.0
        while self._cap.isOpened():
            ok, img = self._cap.read()
            if not ok:
                break
            pos = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            if idx == 0:
                ts = pos if pos > 0 else 0.0
            elif pos > ts:
                ts = pos
            else:
                # Some backends report 0 for every frame, or step back at B-frames
                ts += 1000.0 / self._fps
            yield Frame(image=img, timestamp_ms=ts, index=idx)
            idx += 1

    def release(self) -> None:
        self._cap.release()


# ── Live stream source via FFmpeg ───────────────────────────────────

class RtmpSource(FrameSource):
    """Ingest a stream (anything ffmpeg can open) by piping raw frames from FFmpeg.

    Size and rate come from the arguments, then from the stream itself (ffprobe),
    then from *defaults*.  Calibration is in source pixels, so by default the
    picture must not be scaled.
    """

    def __init__(
        self,
        url: str,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        defaults: RtmpConfig | None = None,
    ):
        self._url = url
        self._w = width
        self._h = height
        self._fps = fps
        self._defaults = defaults or RtmpConfig()
        self._lock = threading.Lock()
        self._interrupted = False
        self._proc: subprocess.Popen | None = None
        self._drain: threading.Thread | None = None

    @property
    def width(self) -> int:
        return self._w or self._defaults.width

    @property
    def height(self) -> int:
        return self._h or self._defaults.height

    @property
    def fps(self) -> float:
        return self._fps or self._defaults.fps

    @property
    def is_live(self) -> bool:
        return True

    def _spawn(self, cmd: list[str]) -> subprocess.Popen | None:
        """Start *cmd*; None when interrupt() was called first."""
        with self._lock:
            if self._interrupted:
                return None
            try:
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"{cmd[0]} is not installed or not on the PATH; live streams need ffmpeg"
                ) from e
            return self._proc

    def _probe(self) -> dict[str, Any]:
        """Ask ffprobe for the stream's size and rate; {} when it can't tell."""
        proc = self._spawn([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation",
            "-of", "json", self._url,
        ])
        if proc is None:
            return {}
        try:
            out, err = proc.communicate(timeout=_PROBE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            logger.warning("ffprobe timed out; using the configured stream size")
            return {}
        try:
            stream = json.loads(out)["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
        except (ValueError, KeyError, IndexError):
            logger.warning("ffprobe could not describe the stream: %s", err.decode(errors="replace").strip())
            return {}
        # ffmpeg turns the picture upright before it scales it
        rotation = next((d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d), 0)
        if round(float(rotation)) % 180 == 90:
            width, height = height, width
        found: dict[str, Any] = {"width": width, "height": height}
        for key in ("avg_frame_rate", "r_frame_rate"):
            num, _, den = str(stream.get(key, "")).partition("/")
            try:
                fps = float(num) / float(den or 1)
            except (ValueError, ZeroDivisionError):
                continue
            if 1.0 <= fps <= 240.0:  # streams without a rate report values like 1000
                found["fps"] = fps
                break
        return found

    def _resolve_format(self) -> None:
        if self._w and self._h and self._fps:
            return
        found = self._probe()
        src_w = found.get("width", self._defaults.width)
        src_h = found.get("height", self._defaults.height)
        if self._w and not self._h:
            self._h = max(2, round(src_h * self._w / src_w))
        elif self._h and not self._w:
            self._w = max(2, round(src_w * self._h / src_h))
        elif not self._w:
            self._w, self._h = src_w, src_h
        self._fps = self._fps or found.get("fps", self._defaults.fps)

    def frames(self) -> Generator[Frame, None, None]:
        self._resolve_format()
        w, h, fps = self.width, self.height, self.fps
        cmd = [
            "ffmpeg",
            "-hide_banner", "-nostdin",
            "-loglevel", "warning",
            "-i", self._url,
            "-map", "0:v:0",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            # Constant rate, each frame showing its own moment.  "-r" would do the same
            # but lags by a frame or more when it lowers the rate.
            "-vf", f"fps={fps}:round=up",
            "-s", f"{w}x{h}",
            "-",
        ]
        logger.info("Starting FFmpeg: %s", " ".join(cmd))
        proc = self._spawn(cmd)
        if proc is None:
            return

        # Without a reader ffmpeg blocks for good once it has filled the pipe with warnings
        last_lines: deque[str] = deque(maxlen=5)

        def drain_stderr() -> None:
            for line in proc.stderr:
                text = line.decode(errors="replace").strip()
                if text:
                    last_lines.append(text)

        self._drain = threading.Thread(target=drain_stderr, name="ffmpeg-stderr", daemon=True)
        self._drain.start()

        idx = 0
        while True:
            buf = bytearray(w * h * 3)
            view = memoryview(buf)
            while view:
                n = proc.stdout.readinto(view)
                if not n:
                    break
                view = view[n:]
            if view:
                break
            img = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
            # ffmpeg emits a constant frame rate, so the index is the stream's own
            # clock.  Reading time would drift whenever detection falls behind.
            yield Frame(image=img, timestamp_ms=idx * 1000.0 / fps, index=idx)
            idx += 1

        code = proc.wait()
        self._drain.join(timeout=2)
        if self._interrupted:
            return
        detail = " | ".join(last_lines)
        if code != 0:
            raise RuntimeError(f"ffmpeg stopped with exit code {code}: {detail or 'no details'}")
        if idx == 0:
            raise RuntimeError(f"The stream delivered no video frames. {detail}".strip())

    def interrupt(self) -> None:
        with self._lock:
            self._interrupted = True
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()  # nothing to save, and SIGTERM can hang in a network read

    def release(self) -> None:
        self.interrupt()
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.wait()
            if self._drain is not None:
                self._drain.join(timeout=2)
            for pipe in (proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()


def create_source(input_type: str, input_path: str, **kwargs) -> FrameSource:
    """Factory to create the appropriate FrameSource.

    *kwargs* (width, height, fps, defaults) only apply to streams.
    """
    if input_type == "file":
        return FileSource(input_path)
    elif input_type == "rtmp":
        return RtmpSource(input_path, **kwargs)
    else:
        raise ValueError(f"Unsupported input_type: {input_type}")
