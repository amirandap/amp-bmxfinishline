"""Rider detection + tracking inside the ROI."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from app.config import AppConfig
from app.core.geometry import distance_outside, polygon_mask
from app.extractors.video.tracking import Tracker
from app.core.types import Detection
from app.extractors.video.yolox import Yolox, find_weights

logger = logging.getLogger(__name__)


class Detector:
    """Finds and follows people and bicycles in one video of *fps* frames per second."""

    def __init__(self, cfg: AppConfig, fps: float = 30.0, live: bool = False):
        self._cfg = cfg.yolo
        self._imgsz = cfg.yolo.live_imgsz if live else cfg.yolo.imgsz
        self._model = Yolox(find_weights(cfg.yolo.model, cfg.yolo.weights_dir), cfg.yolo.device)
        self._tracker = Tracker(
            high=cfg.tracker.track_high_thresh,
            low=cfg.tracker.track_low_thresh,
            new=max(cfg.tracker.new_track_thresh, cfg.yolo.confidence),
            # Configured in frames at 30 fps: a rider stays hidden for a time, not for a
            # number of frames, and at 120 fps 30 frames are only a quarter of a second.
            buffer=max(1, round(cfg.tracker.track_buffer * min(max(fps, 5.0), 240.0) / 30.0)),
            match=cfg.tracker.match_thresh,
        )
        # The tracker gets the weak detections too: it only uses them to keep an existing
        # track alive (motion blur, a rider half hidden by another one).
        self._confidence = min(cfg.yolo.confidence, cfg.tracker.track_low_thresh)
        self._mask: np.ndarray | None = None
        self._mask_key: tuple | None = None
        logger.info("Detector ready  model=%s  device=%s", cfg.yolo.model, self._model.device)

    def _roi_mask(self, frame: np.ndarray, roi_polygon: list[list[float]]) -> np.ndarray:
        key = (frame.shape[:2], tuple(map(tuple, roi_polygon)))
        if key != self._mask_key:
            self._mask = polygon_mask(frame.shape, roi_polygon)
            self._mask_key = key
        return self._mask

    def detect_and_track(
        self,
        frame: np.ndarray,
        roi_polygon: list[list[float]] | None = None,
    ) -> list[Detection]:
        """Run detection + tracking on *frame*, filtering to ROI."""
        # Mask the frame outside the ROI to reduce false positives
        input_frame = frame
        if roi_polygon:
            input_frame = cv2.bitwise_and(frame, frame, mask=self._roi_mask(frame, roi_polygon))
        found = self._model.detect(
            input_frame, self._imgsz, self._cfg.classes, self._confidence, self._cfg.iou,
        )

        detections: list[Detection] = []
        for row, track_id in self._tracker.update(found[:, :4], found[:, 4], found[:, 5]):
            x1, y1, x2, y2, score, kind = found[row].tolist()
            det = Detection(
                track_id=track_id, x1=x1, y1=y1, x2=x2, y2=y2, confidence=score, class_id=int(kind),
            )
            # Filter: bottom-center must be inside ROI.  With some tolerance: a box that
            # is cut off by the picture or by the ROI mask ends on the edge or just past it.
            if roi_polygon and distance_outside(*det.bottom_center, roi_polygon) > 0.02 * frame.shape[0]:
                continue
            detections.append(det)
        return detections
