"""Configuration loader – YAML + .env + env-var overrides."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal, get_origin

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_ENV_PREFIX = "FINISHLINE_"


def load_dotenv(path: str | Path = ".env") -> None:
    """Copy ``KEY=value`` lines from *path* into the environment.

    Variables that are already set win, so a shell or container can override the file.
    """
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1:value.find(value[0], 1)]
        else:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


# At import, not in load_config(): other modules read env vars while they are imported.
load_dotenv()


# ── Pydantic sub-models ────────────────────────────────────────────

class DatabaseConfig(BaseModel):
    url: str = "sqlite:///data/finishline.db"


class YoloConfig(BaseModel):
    # Recommended upgrade: swap to "rtdetr-l.pt" (RT-DETRv2 via ultralytics)
    # for better accuracy at similar speed.  No code changes needed – just a
    # config swap.  Full transformer variant: "rtdetr-x.pt".
    model: str = "yolov8n.pt"
    confidence: float = Field(0.40, ge=0, le=1)
    iou: float = Field(0.45, ge=0, le=1)
    # Longer side of the picture YOLO sees.  Larger finds more riders that partly hide
    # each other and takes longer.  Rounded up to a multiple of 32.  A live stream has
    # to keep up, so it has a setting of its own.
    imgsz: int = Field(960, ge=160, le=2560)
    live_imgsz: int = Field(640, ge=160, le=2560)
    # COCO class IDs: 0=person, 1=bicycle.  Include both so the bicycle bbox
    # bottom-center (front-wheel proxy) can be used as the crossing point.
    classes: list[int] = Field(default_factory=lambda: [0, 1])
    device: str = ""


class TrackerConfig(BaseModel):
    type: Literal["bytetrack", "botsort"] = "bytetrack"
    # Not above yolo.confidence: a rider detected at 0.5 would never get a track,
    # and so never finish, if starting one took 0.6.
    track_high_thresh: float = 0.4
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.4
    # How long a hidden rider keeps their track, in frames at 30 fps (30 = 1 s at any rate)
    track_buffer: int = Field(30, ge=1)
    match_thresh: float = 0.8


class CrossingConfig(BaseModel):
    # Global throttle between ANY two finish events.  Riders finish 50-300 ms
    # apart, so anything above 0 drops real finishers.
    cooldown_seconds: float = Field(0.0, ge=0)
    # YOLO gives one rider two tracks (person + bicycle).  Their crossings count
    # as one when the boxes overlap by more than this fraction.  0 disables.
    dedup_overlap: float = Field(0.5, ge=0, le=1)
    # The finish line is treated as endless by default.  Set a number to ignore
    # crossings of its extension: 0 = only between the two end points,
    # 0.1 = up to 10% of the line's length beyond them.
    line_margin: float | None = Field(None, ge=0)
    # Direction filter – only count crossings in one direction.
    # "any"        – both directions (default, safest for initial setup)
    # "pos_to_neg" – only count when side goes positive→negative (left of line → right)
    # "neg_to_pos" – only count when side goes negative→positive (right of line → left)
    crossing_direction: Literal["any", "pos_to_neg", "neg_to_pos"] = "any"
    # Which point on the detection box to use for crossing.
    # "bottom_center" – foot/wheel contact point (best for upright riders)
    # "center"        – centre of box
    # "top_center"    – top edge mid-point
    # "front_left"    – bottom-left corner  (use when riders move right-to-left)
    # "front_right"   – bottom-right corner (use when riders move left-to-right)
    crossing_point: Literal[
        "bottom_center", "center", "top_center", "front_left", "front_right"
    ] = "bottom_center"
    # Interpolate the crossing timestamp between the frame before and after
    # the line; reduces timing error to sub-frame precision.
    interpolate_timestamp: bool = True


class BurstConfig(BaseModel):
    frames_before: int = Field(10, ge=0)
    frames_after: int = Field(10, ge=0)


class OcrConfig(BaseModel):
    engine: Literal["easyocr", "paddleocr", "tesseract"] = "easyocr"
    confidence_threshold: float = Field(0.55, ge=0, le=1)
    zoom_scale: float = 2.0
    max_digits: int = Field(3, ge=1, le=8)
    # A slow machine must not spend minutes on one rider while others wait
    max_seconds_per_rider: float = Field(15.0, gt=0)
    # Additional scales to try for each crop – empty means only zoom_scale.
    # e.g. [0.5, 1.0, 1.5, 2.0] tries the crop at four scales, then fuses results.
    extra_scales: list[float] = Field(default_factory=lambda: [0.5, 1.0, 1.5])


class CameraConfig(BaseModel):
    check_interval: int = Field(100, ge=1)  # frames between camera movement checks
    displacement_threshold: float = Field(5.0, gt=0)  # px (source resolution) that count as movement


class RtmpConfig(BaseModel):
    # Used when neither the request options nor ffprobe give the stream's own values
    width: int = Field(1920, gt=0)
    height: int = Field(1080, gt=0)
    fps: float = Field(30.0, gt=0)


class UploadConfig(BaseModel):
    max_mb: int = Field(4096, gt=0)
    extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"]
    )


class OutputConfig(BaseModel):
    base_dir: str = "data/outputs"


class AppConfig(BaseModel):
    database: DatabaseConfig = DatabaseConfig()
    yolo: YoloConfig = YoloConfig()
    tracker: TrackerConfig = TrackerConfig()
    crossing: CrossingConfig = CrossingConfig()
    burst: BurstConfig = BurstConfig()
    ocr: OcrConfig = OcrConfig()
    camera: CameraConfig = CameraConfig()
    rtmp: RtmpConfig = RtmpConfig()
    upload: UploadConfig = UploadConfig()
    output: OutputConfig = OutputConfig()


# ── Loader ──────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _parse_env_value(val: str, annotation: Any) -> Any:
    if get_origin(annotation) is not list:
        return val  # pydantic converts numbers and booleans
    if val.lstrip().startswith("["):
        return json.loads(val)
    return [item.strip() for item in val.split(",") if item.strip()]


def _env_overrides() -> dict[str, Any]:
    """Read FINISHLINE_<SECTION>_<FIELD> env vars and map them to nested dict keys.

    Example: FINISHLINE_YOLO_MODEL=yolov8s.pt  →  {"yolo": {"model": "yolov8s.pt"}}

    Variables whose section isn't a config section (FINISHLINE_CONFIG,
    FINISHLINE_CORS_ORIGINS) belong to other parts of the app and are skipped.
    """
    out: dict[str, Any] = {}
    for key, val in os.environ.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        section, _, field = key[len(_ENV_PREFIX):].lower().partition("_")
        section_info = AppConfig.model_fields.get(section)
        if section_info is None or not field:
            continue
        field_info = section_info.annotation.model_fields.get(field)
        if field_info is None:
            logger.warning("Ignoring %s: config section '%s' has no field '%s'", key, section, field)
            continue
        if val == "" and field_info.annotation is not str:
            continue  # "FOO=" in a compose or .env file means "not set"
        out.setdefault(section, {})[field] = _parse_env_value(val, field_info.annotation)
    return out


def _warn_unknown_keys(raw: dict[str, Any], path: Path) -> None:
    for section, values in raw.items():
        info = AppConfig.model_fields.get(section)
        if info is None:
            logger.warning("%s: unknown section '%s' ignored", path, section)
        elif isinstance(values, dict):
            for field in values.keys() - info.annotation.model_fields.keys():
                logger.warning("%s: unknown setting '%s.%s' ignored", path, section, field)


def load_config(path: str | Path | None = None) -> AppConfig:
    path = Path(path or os.getenv("FINISHLINE_CONFIG") or "config.yaml")
    raw: dict[str, Any] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    # A section with every line commented out parses as None
    raw = {k: v for k, v in raw.items() if v is not None}
    _warn_unknown_keys(raw, path)
    raw = _deep_merge(raw, _env_overrides())

    # Handle DATABASE_URL shortcut
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        raw.setdefault("database", {})["url"] = db_url

    return AppConfig(**raw)


# Singleton
_cfg: AppConfig | None = None


def get_config() -> AppConfig:
    global _cfg
    if _cfg is None:
        _cfg = load_config()
    return _cfg
