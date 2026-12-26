"""SoccerNet comparison on a synthetic clip: the camera and all speeds are known."""

import json

import numpy as np
import pandas as pd
import pytest

from src.homography import MID_X, MID_Y, project
from src.soccernet import (
    PITCH_LINES,
    calibration_from_labels,
    homography_from_lines,
    line_error_px,
    load_labels,
    match_people,
    outside_lines_px,
    run_clip,
)
from tests.test_uncertainty import G

NAMES = ["Side line top", "Side line left", "Middle line", "Big rect. left bottom"]


def labelled_lines(names=NAMES, noise=0.0):
    rng = np.random.default_rng(0)
    out = {}
    for name in names:
        axis, value = PITCH_LINES[name]
        t = np.linspace(5, 50, 6)
        pts = np.c_[np.full(6, value), t] if axis == "x" else np.c_[t, np.full(6, value)]
        out[name] = project(G, pts) + rng.normal(0, noise, (6, 2))
    return out


def write_clip(folder, speed=6.0, frames=40):
    """Two people, one running along x at ``speed`` and one standing."""
    lines = {k: [{"x": x / 1920, "y": y / 1080} for x, y in v] for k, v in labelled_lines().items()}
    images, notes = [], []
    for f in range(frames):
        image_id = f"2001{f + 1:06d}"
        images.append({"image_id": image_id, "width": 1920, "height": 1080})
        notes.append({"image_id": image_id, "category_id": 5, "lines": lines})
        for tid, x, y in ((1, 20 + speed * f / 25, 30.0), (2, 30.0, 45.0)):
            u, v = project(G, [[x, y]])[0]
            notes.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "track_id": tid,
                    "bbox_image": {"x": u - 10, "y": v - 50, "w": 20, "h": 50},
                    "bbox_pitch": {"x_bottom_middle": x - MID_X, "y_bottom_middle": y - MID_Y},
                }
            )
    folder.mkdir()
    text = json.dumps({"images": images, "annotations": notes, "info": {}})
    (folder / "Labels-GameState.json").write_text(text)


def test_homography_from_lines_recovers_the_camera():
    H = homography_from_lines(labelled_lines())
    np.testing.assert_allclose(project(H, project(G, [[30.0, 20.0]])), [[30.0, 20.0]], atol=1e-6)
    assert line_error_px(H, labelled_lines()) < 1e-6
    noisy = homography_from_lines(labelled_lines(noise=1.0))
    assert line_error_px(noisy, labelled_lines(noise=1.0)) < 1.5


def test_two_lines_each_way_are_needed():
    assert homography_from_lines(labelled_lines(NAMES[:3])) is None
    assert homography_from_lines(labelled_lines(NAMES[1:])) is None


def test_labels_are_moved_to_our_origin_and_frame_numbers(tmp_path):
    write_clip(tmp_path / "SNGS-1")
    people, lines = load_labels(tmp_path / "SNGS-1" / "Labels-GameState.json")
    first = people[(people["frame"] == 0) & (people["track_id"] == 1)].iloc[0]
    assert (first["pitch_x"], first["pitch_y"]) == pytest.approx((20.0, 30.0))
    assert len(calibration_from_labels(lines)) == 40


def test_perfect_labels_give_the_reference_speed(tmp_path):
    write_clip(tmp_path / "SNGS-1")
    pairs = run_clip(tmp_path / "SNGS-1", None)
    run = pairs[(pairs["ref_id"] == 1) & pairs["speed"].notna()]
    assert len(run) == 26 and not run["mixed"].any()
    np.testing.assert_allclose(run["speed"], 6.0, atol=1e-6)
    middle = run["frame"] == 20  # the Gaussian bends the ends of a track
    np.testing.assert_allclose(run.loc[middle, "speed_matched"], 6.0, atol=0.05)
    np.testing.assert_allclose(run["ref_speed"], 6.0, atol=1e-6)
    np.testing.assert_allclose(run["position_error"], 0, atol=1e-6)


def test_matching_is_one_to_one_and_leaves_strangers_out():
    def table(boxes, ids):
        df = pd.DataFrame(boxes, columns=["x1", "y1", "x2", "y2"])
        return df.assign(frame=0, track_id=ids)

    theirs = table([[0, 0, 10, 20], [100, 0, 110, 20]], [7, 8])
    ours = table([[101, 0, 111, 20], [0, 1, 10, 21], [1, 2, 11, 22], [500, 0, 510, 20]], range(4))
    assert match_people(ours, theirs).tolist() == [8, 7, -1, -1]


def test_outside_lines_is_zero_inside_and_a_distance_outside():
    square = {0: {"Side line top": np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)}}
    df = pd.DataFrame({"frame": 0, "foot_x": [50.0, 130.0], "foot_y": [50.0, 50.0]})
    np.testing.assert_allclose(outside_lines_px(df, square), [0, 30])
