"""Multi-object tracker with time-based lifecycle and optional camera motion correction.

Per-frame step order:
    1. predict (Kalman constant-velocity step by ``dt`` seconds)
    2. apply camera motion correction (if a CMC estimator is configured)
    3. match (gated Hungarian assignment on ``1 - IoU``)
    4. update matched tracks, start tentative tracks, delete misses/expired tracks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tracker.association import match_detections
from tracker.kalman import KalmanBoxFilter


class CMCEstimator(Protocol):
    """Protocol implemented by camera motion correction estimators."""

    def estimate(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        mask_boxes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return a 2x3 affine matrix mapping prev_frame coords -> curr_frame coords."""
        ...


@dataclass
class TrackConfig:
    """Hyperparameters governing matching and track lifecycle."""

    iou_threshold: float = 0.3
    min_hits: int = 3
    max_lost_seconds: float = 2.5
    det_conf_threshold: float = 0.5


@dataclass
class TrackOutput:
    """Confirmed track observation emitted for a single frame."""

    track_id: int
    box: np.ndarray  # [x1, y1, x2, y2]
    score: float
    age_seconds: float
    hits: int


class Track:
    """Single target track managed by :class:`Tracker`."""

    def __init__(
        self,
        track_id: int,
        box_xyxy: np.ndarray,
        score: float,
        timestamp: float,
        min_hits: int,
    ) -> None:
        self.track_id = track_id
        self.kf = KalmanBoxFilter(box_xyxy)
        self.score = float(score)
        self.hits = 1
        self.confirmed = self.hits >= min_hits
        self.seconds_since_update = 0.0
        self.first_seen = float(timestamp)
        self.last_seen = float(timestamp)
        self.last_det_box = np.asarray(box_xyxy[:4], dtype=np.float64).copy()

    def predict(self, dt: float) -> np.ndarray:
        self.seconds_since_update += max(float(dt), 0.0)
        return self.kf.predict(dt)

    def apply_affine(self, M: np.ndarray) -> None:
        self.kf.apply_affine(M)

    def update(self, box_xyxy: np.ndarray, score: float, timestamp: float, min_hits: int) -> None:
        self.kf.update(box_xyxy)
        self.score = float(score)
        self.hits += 1
        self.seconds_since_update = 0.0
        self.last_seen = float(timestamp)
        self.last_det_box = np.asarray(box_xyxy[:4], dtype=np.float64).copy()
        if not self.confirmed and self.hits >= min_hits:
            self.confirmed = True

    @property
    def box_xyxy(self) -> np.ndarray:
        return self.kf.box_xyxy


class Tracker:
    """Stateful multi-object tracker using IoU + Hungarian association."""

    def __init__(
        self,
        config: TrackConfig | None = None,
        cmc: CMCEstimator | None = None,
    ) -> None:
        self.config = config or TrackConfig()
        self.cmc = cmc
        self.tracks: list[Track] = []
        self._next_id = 1
        self._timestamp = 0.0
        self._prev_frame: np.ndarray | None = None
        self._prev_mask_boxes: np.ndarray | None = None
        self.frame_index = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._timestamp = 0.0
        self._prev_frame = None
        self._prev_mask_boxes = None
        self.frame_index = 0

    def update(
        self,
        detections: np.ndarray,
        dt: float,
        frame: np.ndarray | None = None,
    ) -> list[TrackOutput]:
        """Process one frame's detections and return confirmed active tracks.

        Args:
            detections: Array of shape ``(N, 5)`` ``[x1, y1, x2, y2, score]``
                or ``(N, 4)`` ``[x1, y1, x2, y2]``.
            dt: Elapsed time in seconds since the previous frame. For the very
                first frame, ``dt`` is typically ``0.0`` (or ``1.0 / fps``).
            frame: Optional BGR/gray frame used when ``self.cmc`` is enabled.
        """
        dt = max(float(dt), 0.0)
        if self.frame_index > 0:
            self._timestamp += dt

        dets = self._normalize_detections(detections)
        det_boxes = dets[:, :4] if len(dets) else np.zeros((0, 4), dtype=np.float64)
        det_scores = dets[:, 4] if len(dets) else np.zeros((0,), dtype=np.float64)

        # Step 1: predict every active track forward by dt seconds.
        for track in self.tracks:
            track.predict(dt)

        # Step 2: apply camera motion correction to predicted states (if enabled).
        if self.cmc is not None and frame is not None and self._prev_frame is not None and self.tracks:
            M = self.cmc.estimate(self._prev_frame, frame, self._prev_mask_boxes)
            for track in self.tracks:
                track.apply_affine(M)

        pred_boxes = (
            np.stack([t.box_xyxy for t in self.tracks], axis=0)
            if self.tracks
            else np.zeros((0, 4), dtype=np.float64)
        )

        # Step 3: match predicted boxes to detections via gated Hungarian assignment.
        matches, unmatched_tracks, unmatched_dets = match_detections(
            pred_boxes,
            det_boxes,
            iou_threshold=self.config.iou_threshold,
        )

        # Step 4a: update matched tracks.
        for t_idx, d_idx in matches:
            self.tracks[t_idx].update(
                det_boxes[d_idx],
                det_scores[d_idx],
                timestamp=self._timestamp,
                min_hits=self.config.min_hits,
            )

        # Step 4b: prune missed tracks.
        # - Tentative tracks are deleted on their first miss so stray false
        #   positives cannot linger and accumulate hits across frames.
        # - Confirmed tracks survive until seconds_since_update > max_lost_seconds.
        unmatched_set = set(unmatched_tracks)
        kept_tracks: list[Track] = []
        for idx, track in enumerate(self.tracks):
            if idx in unmatched_set:
                if not track.confirmed:
                    continue
                if track.seconds_since_update > self.config.max_lost_seconds:
                    continue
            kept_tracks.append(track)
        self.tracks = kept_tracks

        # Step 4c: spawn tentative tracks for unmatched detections.
        for d_idx in unmatched_dets:
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    box_xyxy=det_boxes[d_idx],
                    score=det_scores[d_idx],
                    timestamp=self._timestamp,
                    min_hits=self.config.min_hits,
                )
            )
            self._next_id += 1

        # Remember previous frame & detected person boxes for next frame's CMC mask.
        if self.cmc is not None and frame is not None:
            self._prev_frame = frame
            self._prev_mask_boxes = det_boxes.copy() if len(det_boxes) else None

        self.frame_index += 1

        # Emit only confirmed tracks that were updated in the current frame.
        outputs: list[TrackOutput] = []
        for track in self.tracks:
            if track.confirmed and track.seconds_since_update == 0.0:
                outputs.append(
                    TrackOutput(
                        track_id=track.track_id,
                        box=track.box_xyxy.copy(),
                        score=track.score,
                        age_seconds=self._timestamp - track.first_seen,
                        hits=track.hits,
                    )
                )
        return outputs

    def _normalize_detections(self, detections: np.ndarray) -> np.ndarray:
        arr = np.asarray(detections, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, 5), dtype=np.float64)
        arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[1] == 4:
            scores = np.ones((len(arr), 1), dtype=np.float64)
            arr = np.hstack([arr, scores])
        elif arr.shape[1] > 5:
            arr = arr[:, :5]
        # Apply confidence filter.
        keep = arr[:, 4] >= self.config.det_conf_threshold
        return arr[keep]
