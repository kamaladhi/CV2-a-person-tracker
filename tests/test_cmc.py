"""Unit tests for 4-DOF Camera Motion Correction (CMC)."""

from __future__ import annotations

import numpy as np

from tracker.cmc import AffineCMC, IDENTITY_AFFINE


def _textured_frame(h: int = 240, w: int = 320, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Draw crisp random corners/squares so Shi-Tomasi finds strong static features.
    for _ in range(120):
        x = int(rng.integers(10, w - 20))
        y = int(rng.integers(10, h - 20))
        s = int(rng.integers(4, 12))
        val = int(rng.integers(120, 255))
        img[y : y + s, x : x + s] = val
    return img


def test_cmc_recovers_translation_with_scale() -> None:
    prev = _textured_frame()
    dx, dy = 10, -6
    curr = np.roll(np.roll(prev, shift=dy, axis=0), shift=dx, axis=1)

    # Simulate preview video at half resolution of detection coordinates (2x scale).
    cmc = AffineCMC(scale_x=2.0, scale_y=2.0, min_inliers=10)
    M = cmc.estimate(prev, curr)

    assert cmc.fallback_count == 0
    assert np.isclose(M[0, 2], dx * 2.0, atol=1.5)
    assert np.isclose(M[1, 2], dy * 2.0, atol=1.5)
    assert np.isclose(M[0, 0], 1.0, atol=0.05)


def test_cmc_falls_back_on_blank_frames() -> None:
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    cmc = AffineCMC(min_inliers=10)
    M = cmc.estimate(blank, blank)

    assert cmc.fallback_count == 1
    assert np.allclose(M, IDENTITY_AFFINE)


def test_cmc_masks_moving_foreground_box() -> None:
    prev = _textured_frame()
    curr = prev.copy()
    # Move a large textured patch inside a masked person box; background stays static.
    box = np.array([[100.0, 60.0, 220.0, 180.0]], dtype=np.float64)
    patch = np.roll(prev[60:180, 100:220], shift=25, axis=1)
    curr[60:180, 100:220] = patch

    cmc = AffineCMC(scale_x=1.0, scale_y=1.0, min_inliers=10)
    M = cmc.estimate(prev, curr, mask_boxes=box)

    assert np.isclose(M[0, 2], 0.0, atol=1.0)
    assert np.isclose(M[1, 2], 0.0, atol=1.0)
