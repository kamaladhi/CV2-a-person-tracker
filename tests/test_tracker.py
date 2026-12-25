"""Unit tests for the baseline tracker, Kalman filter, and association logic."""

from __future__ import annotations

import numpy as np

from tracker import KalmanBoxFilter, TrackConfig, Tracker, iou_matrix, match_detections


def _det(x1: float, y1: float, x2: float, y2: float, score: float = 0.9) -> np.ndarray:
    return np.array([[x1, y1, x2, y2, score]], dtype=np.float64)


def test_iou_matrix_exact_and_disjoint() -> None:
    a = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float64)
    ious = iou_matrix(a, b)
    assert np.isclose(ious[0, 0], 1.0)
    assert np.isclose(ious[0, 1], 50.0 / 150.0)
    assert np.isclose(ious[1, 0], 0.0)
    assert np.isclose(ious[1, 1], 0.0)


def test_match_handles_empty_and_infeasible_rows() -> None:
    empty = np.zeros((0, 4), dtype=np.float64)
    boxes = np.array([[0, 0, 20, 40]], dtype=np.float64)
    assert match_detections(empty, boxes, 0.3) == ([], [], [0])
    assert match_detections(boxes, empty, 0.3) == ([], [0], [])

    # Completely disjoint boxes: every entry gets sentinel cost (must not raise).
    far = np.array([[500, 500, 520, 540]], dtype=np.float64)
    matches, un_t, un_d = match_detections(boxes, far, 0.3)
    assert matches == []
    assert un_t == [0]
    assert un_d == [0]


def test_tentative_track_deleted_on_first_miss() -> None:
    tracker = Tracker(TrackConfig(min_hits=3, max_lost_seconds=2.5))
    dt = 1.0 / 30.0
    box = _det(100, 100, 140, 200)

    # 2 hits -> still tentative.
    assert tracker.update(box, dt) == []
    assert tracker.update(box, dt) == []
    assert len(tracker.tracks) == 1
    assert not tracker.tracks[0].confirmed

    # Single miss -> must be deleted immediately, not kept for 2.5 s.
    assert tracker.update(np.zeros((0, 5)), dt) == []
    assert len(tracker.tracks) == 0


def test_confirmed_track_survives_short_gap() -> None:
    tracker = Tracker(TrackConfig(min_hits=3, max_lost_seconds=2.5, iou_threshold=0.3))
    dt = 1.0 / 30.0
    box = _det(100, 100, 140, 200)

    for _ in range(3):
        out = tracker.update(box, dt)
    assert len(out) == 1
    orig_id = out[0].track_id

    # Drop detections for 0.5 s (15 frames at 30 fps).
    for _ in range(15):
        assert tracker.update(np.zeros((0, 5)), dt) == []

    # Target reappears at the same spot -> keeps the original ID.
    out = tracker.update(box, dt)
    assert len(out) == 1
    assert out[0].track_id == orig_id


def test_confirmed_track_expires_after_max_lost_seconds_with_uneven_dt() -> None:
    tracker = Tracker(TrackConfig(min_hits=3, max_lost_seconds=1.0, iou_threshold=0.3))
    box = _det(50, 50, 90, 150)

    for _ in range(3):
        out = tracker.update(box, dt=0.1)
    orig_id = out[0].track_id

    # Uneven missing intervals summing to 1.2 s > 1.0 s limit.
    for gap in (0.4, 0.3, 0.5):
        tracker.update(np.zeros((0, 5)), dt=gap)
    assert len(tracker.tracks) == 0

    # Reappearing detection gets a brand-new ID (after re-confirmation).
    for _ in range(3):
        out = tracker.update(box, dt=0.1)
    assert len(out) == 1
    assert out[0].track_id != orig_id


def test_crossing_targets_keep_separate_ids() -> None:
    tracker = Tracker(TrackConfig(min_hits=3, max_lost_seconds=1.0, iou_threshold=0.25))
    dt = 1.0 / 10.0

    # Two targets moving in opposite horizontal directions, crossing near x=200.
    w, h = 40.0, 80.0
    id_left = None
    id_right = None
    for k in range(25):
        x_a = 100.0 + k * 8.0   # left -> right
        x_b = 300.0 - k * 8.0   # right -> left
        dets = np.array(
            [
                [x_a, 100.0, x_a + w, 100.0 + h, 0.95],
                [x_b, 100.0, x_b + w, 100.0 + h, 0.95],
            ],
            dtype=np.float64,
        )
        out = tracker.update(dets, dt)
        if k == 4:
            # Identify by current x position well before crossing (k=12.5).
            out_sorted = sorted(out, key=lambda t: t.box[0])
            id_left = out_sorted[0].track_id
            id_right = out_sorted[1].track_id
        if k == 24:
            out_sorted = sorted(out, key=lambda t: t.box[0])
            # After crossing, original left target is now on the right and vice versa.
            assert out_sorted[0].track_id == id_right
            assert out_sorted[1].track_id == id_left


def test_kalman_clamps_negative_size_during_prediction() -> None:
    kf = KalmanBoxFilter(np.array([100.0, 100.0, 120.0, 140.0]))
    # Force strong shrinking velocity.
    kf.x[6] = -1000.0
    kf.x[7] = -1000.0
    box = kf.predict(dt=1.0)
    assert box[2] > box[0]
    assert box[3] > box[1]
    assert kf.x[2] >= 1.0
    assert kf.x[3] >= 1.0
