"""YOLO detection + ByteTrack tracking inside ROI."""

from __future__ import annotations

import logging
import os
import tempfile
import weakref

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from app.config import AppConfig
from app.core.geometry import distance_outside, polygon_mask
from app.core.types import Detection

logger = logging.getLogger(__name__)


def _remove_file(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


class Detector:
    """YOLO detector + tracker wrapper for one video of *fps* frames per second."""

    def __init__(self, cfg: AppConfig, fps: float = 30.0, live: bool = False):
        self._imgsz = cfg.yolo.live_imgsz if live else cfg.yolo.imgsz
        self._cfg = cfg
        device = cfg.yolo.device or None
        self._model = YOLO(cfg.yolo.model)
        if device:
            self._model.to(device)
        self._tracker_cfg = self._build_tracker_yaml(cfg, fps)
        self._cleanup = weakref.finalize(self, _remove_file, self._tracker_cfg)
        self._mask: np.ndarray | None = None
        self._mask_key: tuple | None = None
        logger.info(
            "Detector ready  model=%s  tracker=%s  device=%s",
            cfg.yolo.model, cfg.tracker.type, device or "auto",
        )

    # Ultralytics accepts a YAML file or built-in name for tracker config.
    # We write a temp YAML so we can customise params.
    @staticmethod
    def _build_tracker_yaml(cfg: AppConfig, fps: float = 30.0) -> str:
        # Every key the tracker class reads has to be there: a custom file replaces
        # ultralytics' own bytetrack.yaml / botsort.yaml instead of extending it.
        tracker_dict = {
            "tracker_type": cfg.tracker.type,
            "track_high_thresh": cfg.tracker.track_high_thresh,
            "track_low_thresh": cfg.tracker.track_low_thresh,
            "new_track_thresh": max(cfg.tracker.new_track_thresh, cfg.yolo.confidence),
            # Configured in frames at 30 fps: a rider stays hidden for a time, not for a
            # number of frames, and at 120 fps 30 frames are only a quarter of a second.
            "track_buffer": max(1, round(cfg.tracker.track_buffer * min(max(fps, 5.0), 240.0) / 30.0)),
            "match_thresh": cfg.tracker.match_thresh,
            "fuse_score": True,
        }
        if cfg.tracker.type == "botsort":
            tracker_dict.update(
                gmc_method="none",  # the finish-line camera stands still
                proximity_thresh=0.5,
                appearance_thresh=0.8,
                with_reid=False,
                model="auto",
            )
        with tempfile.NamedTemporaryFile(
            mode="w", prefix="finishline-tracker-", suffix=".yaml", delete=False
        ) as tmp:
            yaml.dump(tracker_dict, tmp)
        return tmp.name

    def close(self) -> None:
        """Delete the temporary tracker config."""
        self._cleanup()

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
        # Optionally mask frame outside ROI to reduce false positives
        input_frame = frame
        if roi_polygon:
            input_frame = cv2.bitwise_and(frame, frame, mask=self._roi_mask(frame, roi_polygon))

        results = self._model.track(
            input_frame,
            persist=True,
            # The tracker gets the weak detections too: it only uses them to keep an
            # existing track alive (motion blur, a rider half hidden by another one).
            # Starting a track takes yolo.confidence, see _build_tracker_yaml.
            conf=min(self._cfg.yolo.confidence, self._cfg.tracker.track_low_thresh),
            iou=self._cfg.yolo.iou,
            imgsz=self._imgsz,
            classes=self._cfg.yolo.classes,
            tracker=self._tracker_cfg,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            # box fields: xyxy, id, conf, cls
            if box.id is None:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            tid = int(box.id[0].item())
            conf = float(box.conf[0].item())
            cls = int(box.cls[0].item())
            det = Detection(
                track_id=tid, x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=conf, class_id=cls,
            )
            # Filter: bottom-center must be inside ROI.  With some tolerance: a box that
            # is cut off by the picture or by the ROI mask ends on the edge or just past it.
            if roi_polygon and distance_outside(*det.bottom_center, roi_polygon) > 0.02 * frame.shape[0]:
                continue
            detections.append(det)

        return detections
