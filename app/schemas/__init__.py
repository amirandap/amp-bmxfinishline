"""Pydantic request / response schemas."""

from __future__ import annotations

import datetime
from typing import Annotated, Any, Dict, List, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)


def _as_utc(value: datetime.datetime) -> datetime.datetime:
    """Database timestamps are naive UTC; say so, or browsers read them as local time."""
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


UtcDatetime = Annotated[datetime.datetime, AfterValidator(_as_utc)]
RaceName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
# 8 characters is the column width; Postgres rejects more, and rejects NUL bytes
Bib = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=8, pattern=r"^[^\x00-\x1f\x7f]*$"),
]
FrameSize = Annotated[List[Annotated[int, Field(ge=1, le=100_000)]], Field(min_length=2, max_length=2)]
Point = Annotated[List[FiniteFloat], Field(min_length=2, max_length=2)]


# ── Race ────────────────────────────────────────────────────────────

class RaceCreate(BaseModel):
    name: RaceName


class RacePatch(BaseModel):
    name: Optional[RaceName] = None
    video_path: Optional[str] = Field(None, min_length=1, description="Server-side path of a video that exists")

    @model_validator(mode="after")
    def _changes_something(self):
        if self.name is None and self.video_path is None:
            raise ValueError("Give a name or a video_path")
        return self


class RaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    created_at: Optional[UtcDatetime] = None
    roi_polygon: Optional[List[List[float]]] = None
    finish_line: Optional[List[List[float]]] = None
    reading_zone: Optional[List[List[float]]] = None
    calibration_size: Optional[List[int]] = None
    video_path: Optional[str] = None


# ── Calibration ─────────────────────────────────────────────────────

class CalibrationIn(BaseModel):
    roi_polygon: List[Point] = Field(..., min_length=3, description="Polygon ROI as [[x,y], ...]")
    finish_line: List[Point] = Field(..., min_length=2, max_length=2, description="Finish line [[x1,y1],[x2,y2]]")
    reading_zone: Optional[List[Point]] = Field(None, description="Optional bib reading zone polygon")
    calibration_size: Optional[FrameSize] = Field(None, description="[w, h] of the frame the shapes were drawn on")

    @field_validator("finish_line")
    @classmethod
    def _line_has_length(cls, line):
        if line[0] == line[1]:
            raise ValueError("finish_line needs two different points")
        return line

    @field_validator("reading_zone")
    @classmethod
    def _zone_is_polygon(cls, zone):
        if not zone:
            return None
        if len(zone) < 3:
            raise ValueError("reading_zone must have at least 3 points")
        return zone


class CalibrationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    roi_polygon: Optional[List[List[float]]] = None
    finish_line: Optional[List[List[float]]] = None
    reading_zone: Optional[List[List[float]]] = None
    calibration_size: Optional[List[int]] = None


class AutoDetectIn(BaseModel):
    """Request body for the POST /calibration/auto-detect endpoint."""
    video_path: Optional[str] = Field(
        None,
        description="Server-side path to the video file, as returned by /upload."
        "  Default: the race's last uploaded or processed video.",
    )
    frame_no: int = Field(0, ge=0, description="Frame index to sample (0 = first frame)")
    t_ms: Optional[FiniteFloat] = Field(
        None, ge=0,
        description="Time to sample, as in GET /frame.  Takes precedence over frame_no.",
    )
    orientation: str = Field(
        "horizontal",
        pattern="^(horizontal|vertical)$",
        description="Expected finish-line orientation in the frame",
    )
    angle_thresh_deg: float = Field(
        25.0, ge=1.0, le=45.0,
        description="Max deviation from target axis to consider a segment (degrees)",
    )
    expected_y_frac: Optional[List[FiniteFloat]] = Field(
        None,
        min_length=2, max_length=2,
        description="[lo, hi] band (0–1) where the finish line is expected: measured down the "
        "frame for a horizontal line, across it for a vertical one.  "
        "Default: [0.3, 0.95] for horizontal, [0.05, 0.95] for vertical.",
    )
    roi_xywh: Optional[List[int]] = Field(
        None, min_length=4, max_length=4,
        description="Crop region [x, y, w, h] in pixels; None = auto (full width × bottom 80 % "
        "for a horizontal line, the full frame for a vertical one)",
    )
    save: bool = Field(True, description="Persist the detected finish line to the race record")

    @model_validator(mode="after")
    def _band_is_ordered(self):
        band = self.expected_y_frac
        if band is not None and not 0.0 <= band[0] < band[1] <= 1.0:
            raise ValueError("expected_y_frac must be [lo, hi] with 0 <= lo < hi <= 1")
        return self


# ── Processing ──────────────────────────────────────────────────────

class ProcessOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    # Stream size and rate; ignored for files
    width: Optional[int] = Field(None, ge=16, le=7680)
    height: Optional[int] = Field(None, ge=16, le=4320)
    fps: Optional[FiniteFloat] = Field(None, gt=0, le=1000)
    reset: bool = Field(
        False,
        description="Delete this race's AUTO_OK / NEEDS_REVIEW arrivals before the run",
    )


class ProcessStartIn(BaseModel):
    input_type: str = Field(..., pattern="^(file|rtmp|photos)$")
    input: str = Field(..., min_length=1)
    options: Optional[ProcessOptions] = None


class ProcessStatusOut(BaseModel):
    state: str  # idle | running | stopping | finished | error
    frames_processed: int = 0
    total_frames: Optional[int] = None
    arrivals_detected: int = 0
    error: Optional[str] = None
    camera_moved: bool = False


# ── Arrival ─────────────────────────────────────────────────────────

class ArrivalOut(BaseModel):
    id: str
    race_id: str
    track_id: Optional[int] = None
    timestamp_ms: float
    bib: Optional[str] = None
    confidence: float = 0.0
    candidates: Optional[List[Dict[str, Any]]] = None
    status: str
    auto_position: Optional[int] = None
    manual_position: Optional[int] = None
    crossing_frame_path: Optional[str] = None
    burst_dir: Optional[str] = None
    merged_into: Optional[str] = None
    edited: bool = False  # added or corrected by a person; survives a reset
    # Dense 1..N rank, the same number the exports show.  None once merged away.
    effective_position: Optional[int] = None
    gallery_confidence: Optional[float] = None
    bbox: Optional[List[float]] = None
    has_image: bool = False
    has_crop: bool = False


class ArrivalCreate(BaseModel):
    bib: Optional[Bib] = None
    timestamp_ms: FiniteFloat = Field(..., ge=0)
    status: str = Field("MANUAL_OK", pattern="^(MANUAL_OK|NEEDS_REVIEW|AUTO_OK)$")


class ArrivalPatch(BaseModel):
    bib: Optional[Bib] = Field(None, description='New bib; "" clears it, null leaves it alone')
    status: Optional[str] = Field(None, pattern="^(MANUAL_OK|NEEDS_REVIEW|AUTO_OK)$")


class ReorderIn(BaseModel):
    arrival_ids_in_order: List[str] = Field(..., description="May be partial; the rest keep their order after these")

    @field_validator("arrival_ids_in_order")
    @classmethod
    def _ids_are_unique(cls, ids):
        if len(set(ids)) != len(ids):
            raise ValueError("arrival_ids_in_order contains duplicates")
        return ids


class MergeIn(BaseModel):
    keep_id: str
    merge_id: str
    bib: Optional[Bib] = Field(None, description='Bib for the kept row; "" clears it, null uses what the rows have')


class BurstOut(BaseModel):
    frames: List[str]


# ── Audit log ───────────────────────────────────────────────────────

class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    arrival_id: Optional[str] = None
    action: str
    detail: Optional[Any] = None
    created_at: Optional[UtcDatetime] = None
