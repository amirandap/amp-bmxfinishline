"""Writes a candidate's photos to disk, as the evidence for its arrival."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

from app.core.types import Candidate, Frame

logger = logging.getLogger(__name__)


def write_jpeg(path: str, image: np.ndarray) -> None:
    """``cv2.imwrite`` that raises: it returns False on a full disk or a bad path."""
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not write image {path}")


def save_burst(
    event: Candidate,
    burst_frames: list[Frame],
    base_dir: str,
    race_id: str,
    run_id: str = "",
) -> tuple[str, str]:
    """Persist burst frames and crossing thumbnail to disk.

    Tracker ids restart with every run, so *run_id* keeps a second run of the same
    race from overwriting the evidence of the first.

    Returns (crossing_frame_path, burst_dir).
    """
    burst_dir = os.path.join(base_dir, race_id, run_id, f"track_{event.track_id}")
    Path(burst_dir).mkdir(parents=True, exist_ok=True)

    paths: dict[int, str] = {}
    for i, f in enumerate(burst_frames):
        paths[f.index] = os.path.join(burst_dir, f"frame_{i:04d}_ts{int(f.timestamp_ms)}.jpg")
        write_jpeg(paths[f.index], f.image)

    crossing_path = ""
    if paths:
        # The crossing frame itself, or the closest one when it isn't in the burst
        crossing_path = paths[min(paths, key=lambda index: abs(index - event.frame_index))]

    logger.info("Burst saved  track=%d  dir=%s  frames=%d", event.track_id, burst_dir, len(burst_frames))
    return crossing_path, burst_dir
