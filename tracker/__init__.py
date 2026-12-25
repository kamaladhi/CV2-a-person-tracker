"""Multi-object tracker built from scratch (Kalman + IoU/Hungarian + optional CMC)."""

from tracker.association import iou_matrix, match_detections
from tracker.kalman import KalmanBoxFilter, cxcywh_to_xyxy, xyxy_to_cxcywh
from tracker.tracker import Track, TrackConfig, Tracker

__all__ = [
    "KalmanBoxFilter",
    "Track",
    "TrackConfig",
    "Tracker",
    "cxcywh_to_xyxy",
    "iou_matrix",
    "match_detections",
    "xyxy_to_cxcywh",
]
