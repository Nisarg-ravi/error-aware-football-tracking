"""Tracking tests on synthetic boxes with known identities. No model, no video, no network."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.track as track
from src.detect import DETECTION_COLUMNS, detections_to_frame
from src.track import (
    TRACK_COLUMNS,
    ByteTracker,
    associate,
    kalman_init,
    kalman_predict,
    kalman_update,
    summarise_tracks,
    track_detections,
    xyah_to_xyxy,
    xyxy_to_xyah,
)


def box(cx, cy=100.0, w=20.0, h=50.0):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def run(tracker, frames):
    """frames: list of (boxes, scores). Returns the list of ID arrays."""
    return [tracker.update(np.array(b, dtype=float), np.array(s, dtype=float)) for b, s in frames]


# --------------------------------------------------------------------------- Kalman


def test_box_conversion_round_trip():
    b = np.array([10.0, 20.0, 34.0, 80.0])
    np.testing.assert_allclose(xyxy_to_xyah(b), [22, 50, 24 / 60, 60])
    np.testing.assert_allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b)


def test_kalman_gain_hand_computed():
    # h = 100: sigma_pos = 5, sigma_vel = 0.625.
    # P0 = (2*5)^2 + (10*0.625)^2 = 139.0625, plus Q = 25 -> prior variance 164.0625.
    # R = 25 -> gain K = 164.0625 / 189.0625 = 0.8678.
    x, P = kalman_predict(*kalman_init(np.array([0.0, 0.0, 0.4, 100.0])))
    assert P[0, 0] == pytest.approx(164.0625)
    x_new, P_new = kalman_update(x, P, np.array([10.0, 0.0, 0.4, 100.0]))
    K = 164.0625 / 189.0625
    assert x_new[0] == pytest.approx(10 * K)
    assert P_new[0, 0] == pytest.approx((1 - K) * 164.0625)


def test_kalman_learns_constant_velocity():
    x, P = kalman_init(np.array([0.0, 0.0, 0.4, 50.0]))
    for t in range(1, 60):
        x, P = kalman_predict(x, P)
        x, P = kalman_update(x, P, np.array([3.0 * t, -1.0 * t, 0.4, 50.0]))
    np.testing.assert_allclose(x[4:6], [3.0, -1.0], atol=0.01)


def test_kalman_uncertainty_grows_unseen_and_shrinks_when_measured():
    x, P = kalman_init(np.array([0.0, 0.0, 0.4, 50.0]))
    variances = []
    for _ in range(5):
        x, P = kalman_predict(x, P)
        variances.append(P[0, 0])
    assert (np.diff(variances) > 0).all()
    _, P_new = kalman_update(x, P, x[:4])
    assert P_new[0, 0] < P[0, 0]


# --------------------------------------------------------------------------- association


def test_associate_is_globally_optimal_not_greedy():
    # Greedy takes 0.1 first and is forced into 0.9 (total 1.0). Optimal total is 0.5.
    cost = np.array([[0.1, 0.2], [0.3, 0.9]])
    matches, _, _ = associate(cost, max_cost=1.0)
    assert sorted(matches) == [(0, 1), (1, 0)]


def test_associate_respects_gate_and_reports_unmatched():
    cost = np.array([[0.2, 0.95, 0.99], [0.9, 0.95, 0.99]])
    matches, free_rows, free_cols = associate(cost, max_cost=0.8)
    assert matches == [(0, 0)]
    assert free_rows == [1] and free_cols == [1, 2]


# --------------------------------------------------------------------------- tracker


def test_single_player_keeps_one_id_and_first_frame_is_confirmed():
    ids = run(ByteTracker(), [([box(100 + 3 * t)], [0.9]) for t in range(30)])
    assert {int(i[0]) for i in ids} == {1}


def test_new_track_needs_a_second_detection():
    # A one-frame false positive after frame 1 never gets a visible ID.
    steady = [box(100)]
    frames = [(steady, [0.9])] * 3 + [([*steady, box(500)], [0.9, 0.9])] + [(steady, [0.9])] * 3
    ids = run(ByteTracker(), frames)
    assert ids[3].tolist() == [1, -1]
    assert all(i.tolist() == [1] for i in ids[4:])


def test_id_survives_short_occlusion_but_not_a_long_one():
    def ids_after_gap(gap):
        frames = [([box(100 + 3 * t)], [0.9]) for t in range(20)]
        frames += [([], [])] * gap
        frames += [([box(100 + 3 * t)], [0.9]) for t in range(20 + gap, 25 + gap)]
        return run(ByteTracker(track_buffer=30), frames)[-1].tolist()

    assert ids_after_gap(15) == [1]
    assert ids_after_gap(40) != [1]


def test_weak_box_continues_a_track_only_with_stage_two():
    # Player half hidden for 5 frames: score drops to 0.3, box is still there.
    scores = [0.9] * 10 + [0.3] * 5 + [0.9] * 5
    frames = [([box(100 + 2 * t)], [s]) for t, s in enumerate(scores)]
    two_stage = run(ByteTracker(high_thresh=0.5, low_thresh=0.1), frames)
    one_stage = run(ByteTracker(high_thresh=0.5, low_thresh=0.5), frames)
    assert [int(i[0]) for i in two_stage] == [1] * 20
    assert [int(i[0]) for i in one_stage[10:15]] == [-1] * 5


def test_weak_box_never_starts_a_track():
    ids = run(ByteTracker(), [([box(100)], [0.3])] * 10)
    assert all(i.tolist() == [-1] for i in ids)


def _crossing():
    """A runs right, B runs left, on the same line. Row 0 is always A, row 1 always B."""
    return [([box(100 + 6 * t), box(238 - 6 * t)], [0.9, 0.9]) for t in range(24)]


def test_crossing_players_keep_ids_because_of_the_motion_model(monkeypatch):
    ids = run(ByteTracker(), _crossing())
    assert ids[0].tolist() == ids[-1].tolist()

    # Same scene without velocity: IoU alone hands each player the other's ID.
    monkeypatch.setattr(track, "F", np.eye(8))
    ids = run(ByteTracker(), _crossing())
    assert ids[0].tolist() == ids[-1].tolist()[::-1]


def test_bad_input_raises():
    with pytest.raises(ValueError):
        ByteTracker(high_thresh=0.2, low_thresh=0.5)
    with pytest.raises(ValueError):
        ByteTracker().update(np.zeros((2, 4)), np.zeros(3))


def test_ids_match_ultralytics_bytetrack():
    """Same detections, same settings, same IDs as the library implementation."""
    pytest.importorskip("lap")  # solver used by ultralytics' trackers
    byte_tracker = pytest.importorskip("ultralytics.trackers.byte_tracker")
    boxes_cls = pytest.importorskip("ultralytics.engine.results").Boxes
    rng = np.random.default_rng(0)
    args = SimpleNamespace(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
    )
    ours, theirs = ByteTracker(), byte_tracker.BYTETracker(args)
    pos = rng.uniform([100, 100], [900, 500], size=(20, 2))
    vel = rng.normal(0, 3, size=(20, 2))
    for _ in range(120):
        pos += vel
        seen = rng.random(20) > 0.1  # 10% missed detections
        centres = pos[seen] + rng.normal(0, 1, size=(seen.sum(), 2))
        boxes = np.array([box(x, y) for x, y in centres])
        scores = rng.uniform(0.15, 0.95, size=len(boxes))
        got = ours.update(boxes, scores)
        table = np.c_[boxes, scores, np.zeros(len(boxes))]
        out = theirs.update(boxes_cls(table, orig_shape=(720, 1280)))
        want = np.full(len(boxes), -1)
        if len(out):
            want[out[:, 7].astype(int)] = out[:, 4].astype(int)
        np.testing.assert_array_equal(got, want)


# --------------------------------------------------------------------------- whole clip


def _table(rows):
    return pd.concat([detections_to_frame(*r) for r in rows], ignore_index=True)


def test_track_detections_ignores_ball_and_keeps_raw_boxes():
    rng = np.random.default_rng(1)
    rows = []
    for t in range(10):
        noisy = box(100 + 3 * t + rng.normal())
        rows.append((t, [noisy, box(300, w=10, h=10)], [0.9, 0.9], [0, 32]))
    df = _table(rows)
    out = track_detections(df)
    assert list(out.columns) == TRACK_COLUMNS
    assert out["track_id"].unique().tolist() == [1]
    people = df[df["cls"] == 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(out[DETECTION_COLUMNS], people)  # untouched, not filtered


def test_track_detections_counts_empty_frames():
    # Nothing at all between frame 4 and frame 60: the old ID must have expired.
    rows = [(t, [box(100)], [0.9], [0]) for t in [*range(5), *range(60, 65)]]
    assert track_detections(_table(rows))["track_id"].nunique() == 2
    assert track_detections(pd.DataFrame(columns=DETECTION_COLUMNS)).empty


def test_summary_counts_gaps():
    df = pd.DataFrame({"track_id": [1, 1, 1, 2], "frame": [0, 1, 3, 0]})
    s = summarise_tracks(df, fps=2)
    assert s["ids"] == 2
    assert s["ids_under_1s"] == 1  # ID 2 spans one frame
    assert s["missing_inside_tracks_pct"] == pytest.approx(100 * (1 - 4 / 5))
