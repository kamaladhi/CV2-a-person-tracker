"""4-DOF Camera Motion Correction (CMC) using sparse optical flow + RANSAC.

Estimates a partial affine transform (translation, rotation, uniform scale):
    M = [A | t]
mapping coordinates from the previous frame to the current frame.

Person bounding boxes are masked out before selecting corners so the motion
estimate reflects the static background rather than moving pedestrians.
"""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY_AFFINE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


class AffineCMC:
    """Sparse Lucas-Kanade + RANSAC partial-affine camera motion estimator."""

    def __init__(
        self,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        max_width: int = 960,
        max_corners: int = 300,
        quality_level: float = 0.01,
        min_distance: int = 12,
        min_inliers: int = 15,
        ransac_threshold: float = 3.0,
        mask_pad_px: int = 6,
    ) -> None:
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_y)
        self.max_width = int(max_width)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.min_inliers = int(min_inliers)
        self.ransac_threshold = float(ransac_threshold)
        self.mask_pad_px = int(mask_pad_px)

        self.call_count = 0
        self.fallback_count = 0

    def reset_stats(self) -> None:
        self.call_count = 0
        self.fallback_count = 0

    def _to_work_gray(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        down = 1.0
        if self.max_width > 0 and w > self.max_width:
            down = w / float(self.max_width)
            new_h = max(int(round(h / down)), 1)
            gray = cv2.resize(gray, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
        return gray, down

    def _build_mask(
        self,
        shape: tuple[int, int],
        mask_boxes: np.ndarray | None,
        total_sx: float,
        total_sy: float,
    ) -> np.ndarray:
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        if mask_boxes is None or len(mask_boxes) == 0:
            return mask
        pad = self.mask_pad_px
        for box in mask_boxes:
            x1 = max(int(np.floor(box[0] / total_sx)) - pad, 0)
            y1 = max(int(np.floor(box[1] / total_sy)) - pad, 0)
            x2 = min(int(np.ceil(box[2] / total_sx)) + pad, w)
            y2 = min(int(np.ceil(box[3] / total_sy)) + pad, h)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def estimate(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        mask_boxes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate 2x3 affine matrix in detection/tracker coordinate space."""
        self.call_count += 1

        prev_gray, down = self._to_work_gray(prev_frame)
        curr_gray, _ = self._to_work_gray(curr_frame)
        if prev_gray.shape != curr_gray.shape:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        total_sx = self.scale_x * down
        total_sy = self.scale_y * down

        mask = self._build_mask(prev_gray.shape, mask_boxes, total_sx, total_sy)
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
        )
        if prev_pts is None or len(prev_pts) < self.min_inliers:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if curr_pts is None or status is None:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        valid = status.reshape(-1) == 1
        p0 = prev_pts[valid].reshape(-1, 2)
        p1 = curr_pts[valid].reshape(-1, 2)
        if len(p0) < self.min_inliers:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        M_work, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=500,
            confidence=0.99,
        )
        if M_work is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        if not np.all(np.isfinite(M_work)):
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        # Reject implausible warps (e.g., severe motion blur or scene cuts).
        scale = float(np.hypot(M_work[0, 0], M_work[1, 0]))
        max_shift = 0.25 * max(prev_gray.shape)
        if not (0.8 <= scale <= 1.25) or np.hypot(M_work[0, 2], M_work[1, 2]) > max_shift:
            self.fallback_count += 1
            return IDENTITY_AFFINE.copy()

        # Conjugate S @ M_work @ S^-1 to map from working pixels -> detection coords.
        M_det = np.array(
            [
                [M_work[0, 0], M_work[0, 1] * (total_sx / total_sy), M_work[0, 2] * total_sx],
                [M_work[1, 0] * (total_sy / total_sx), M_work[1, 1], M_work[1, 2] * total_sy],
            ],
            dtype=np.float64,
        )
        return M_det
