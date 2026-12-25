"""Constant-velocity Kalman filter for 2D bounding boxes.

State vector (8D):
    x = [cx, cy, w, h, vx, vy, vw, vh]^T

Measurement vector (4D):
    z = [cx, cy, w, h]^T

All velocities are in pixels per second so prediction scales cleanly with
variable frame intervals ``dt`` (in seconds).
"""

from __future__ import annotations

import numpy as np


def xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, w, h]."""
    x1, y1, x2, y2 = box[:4]
    w = max(float(x2 - x1), 1.0)
    h = max(float(y2 - y1), 1.0)
    cx = float(x1) + 0.5 * w
    cy = float(y1) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h, ...] to [x1, y1, x2, y2], clamping box size."""
    cx, cy = float(state[0]), float(state[1])
    w = max(float(state[2]), 1.0)
    h = max(float(state[3]), 1.0)
    return np.array(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
        dtype=np.float64,
    )


class KalmanBoxFilter:
    """Linear constant-velocity Kalman filter with variable-dt support."""

    def __init__(self, init_box_xyxy: np.ndarray) -> None:
        z = xyxy_to_cxcywh(init_box_xyxy)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z

        # Measurement matrix H maps 8D state -> 4D box observation.
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Scale initial uncertainty by object size so small & large targets behave similarly.
        size = max(z[2], z[3], 10.0)
        pos_var = (0.05 * size) ** 2
        vel_var = (0.5 * size) ** 2
        self.P = np.diag([pos_var, pos_var, pos_var, pos_var, vel_var, vel_var, vel_var, vel_var])

        # Base measurement noise (scaled inside update by current box size).
        self._r_pos = 0.05
        self._r_size = 0.05
        # Base process acceleration std as a fraction of box size (pixels / s^2).
        self._q_pos = 0.5
        self._q_size = 0.25

    def _transition_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        return F

    def _process_noise(self, dt: float) -> np.ndarray:
        """Continuous white-noise acceleration process covariance Q(dt)."""
        size = max(self.x[2], self.x[3], 10.0)
        a_pos = self._q_pos * size
        a_size = self._q_size * size

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        Q = np.zeros((8, 8), dtype=np.float64)
        for idx, accel in enumerate((a_pos, a_pos, a_size, a_size)):
            q = accel * accel
            Q[idx, idx] = 0.25 * dt4 * q
            Q[idx, idx + 4] = 0.5 * dt3 * q
            Q[idx + 4, idx] = 0.5 * dt3 * q
            Q[idx + 4, idx + 4] = dt2 * q
        return Q

    def _measurement_noise(self) -> np.ndarray:
        w = max(self.x[2], 10.0)
        h = max(self.x[3], 10.0)
        return np.diag(
            [
                (self._r_pos * w) ** 2,
                (self._r_pos * h) ** 2,
                (self._r_size * w) ** 2,
                (self._r_size * h) ** 2,
            ]
        )

    def predict(self, dt: float) -> np.ndarray:
        """Advance state and covariance by ``dt`` seconds."""
        dt = max(float(dt), 0.0)
        F = self._transition_matrix(dt)
        Q = self._process_noise(dt)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        # Clamp width and height so long occlusions never produce inverted boxes.
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        return self.box_xyxy

    def update(self, box_xyxy: np.ndarray) -> np.ndarray:
        """Correct state using an observed [x1, y1, x2, y2] box."""
        z = xyxy_to_cxcywh(box_xyxy)
        R = self._measurement_noise()

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T

        self.x = self.x + K @ y
        # Joseph form keeps covariance symmetric and positive semi-definite.
        I_KH = np.eye(8, dtype=np.float64) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        return self.box_xyxy

    def apply_affine(self, M: np.ndarray) -> None:
        """Warp internal state & covariance using a 2x3 camera-motion affine matrix.

        ``M = [A | t]`` maps coordinates from the previous frame to the current frame.
        """
        A = np.asarray(M[:2, :2], dtype=np.float64)
        t = np.asarray(M[:2, 2], dtype=np.float64)
        scale = float(np.hypot(A[0, 0], A[1, 0]))
        if not np.isfinite(scale) or scale <= 1e-3:
            return

        # Warp center position and velocity direction/magnitude.
        self.x[:2] = A @ self.x[:2] + t
        self.x[4:6] = A @ self.x[4:6]
        # Scale box size and size velocity uniformly for 4-DOF partial affine.
        self.x[2] = max(self.x[2] * scale, 1.0)
        self.x[3] = max(self.x[3] * scale, 1.0)
        self.x[6] *= scale
        self.x[7] *= scale

        # Propagate covariance P -> G P G^T.
        G = np.zeros((8, 8), dtype=np.float64)
        G[0:2, 0:2] = A
        G[2, 2] = scale
        G[3, 3] = scale
        G[4:6, 4:6] = A
        G[6, 6] = scale
        G[7, 7] = scale
        self.P = G @ self.P @ G.T

    @property
    def box_xyxy(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.x)
