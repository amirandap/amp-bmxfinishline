"""Shared data types used across core modules."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core.geometry import bbox_bottom_center


@dataclass
class Detection:
    """A single detected/tracked object in a frame."""
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    bottom_center: tuple[float, float] = field(init=False)

    def __post_init__(self):
        self.bottom_center = bbox_bottom_center(self.x1, self.y1, self.x2, self.y2)

    def crossing_point(self, mode: str) -> tuple[float, float]:
        """Return the configured reference point used for crossing detection.

        Modes
        -----
        bottom_center  – mid-point of the bottom edge (foot / wheel contact)
        center         – centre of the bounding box
        top_center     – mid-point of the top edge
        front_left     – bottom-left corner  (for riders travelling right→left)
        front_right    – bottom-right corner (for riders travelling left→right)
        """
        cx = (self.x1 + self.x2) / 2.0
        cy = (self.y1 + self.y2) / 2.0
        if mode == "center":
            return cx, cy
        if mode == "top_center":
            return cx, self.y1
        if mode == "front_left":
            return self.x1, self.y2
        if mode == "front_right":
            return self.x2, self.y2
        # default: bottom_center
        return self.bottom_center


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


@dataclass
class Candidate:
    """One participant at the line, as an extractor hands it to processing."""
    track_id: int
    timestamp_ms: float       # sub-frame interpolated when enabled
    frame_index: int
    detection: Detection | None  # None: the whole photo is the participant
    interpolated: bool = False  # True when timestamp was sub-frame refined
    # The same rider's other track (person for a bicycle, bicycle for a person)
    partner_id: int | None = None
    # Earlier ids of these two tracks, from before the tracker lost them
    former_ids: tuple[int, ...] = ()
    # False when nobody saw the crossing: the rider was hidden and turned up beyond the line
    observed: bool = True
