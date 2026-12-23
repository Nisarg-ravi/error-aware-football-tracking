"""Homography tests against known mappings and a drawn pitch. No video, no network."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src.homography import (
    H_COLUMNS,
    LENGTH,
    WIDTH,
    calibrate_clip,
    dlt,
    find_paint,
    leave_one_out_error,
    load_keypoints,
    measure_fit,
    missing_lines,
    normalising_transform,
    pitch_keypoints,
    pitch_line_points,
    project,
    refine_to_lines,
    reprojection_error,
    to_pitch,
)

SIZE = (1080, 1920)


def camera(pan=0.0, tilt=33.0, focal=1500.0, height=22.0, back=45.0):
    """Pitch-to-image homography of a real pinhole camera beside the halfway line."""
    a, p = np.deg2rad(tilt - 14), np.deg2rad(pan)
    # Camera axes in pitch coordinates (x right, y towards the camera, z up).
    fwd = np.array([np.sin(p) * np.cos(a), -np.cos(p) * np.cos(a), -np.sin(a)])
    right = np.array([np.cos(p), np.sin(p), 0.0])
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    c = np.array([LENGTH / 2, WIDTH + back, height])
    K = np.array([[focal, 0, SIZE[1] / 2], [0, focal, SIZE[0] / 2], [0, 0, 1]])
    G = K @ np.c_[R[:, 0], R[:, 1], -R @ c]  # points on the ground have z = 0
    return G / G[2, 2]


def draw_pitch(G):
    """Blurred, noisy picture of a green pitch with 12 cm white lines."""
    img = np.full((*SIZE, 3), (60, 140, 80), dtype=np.uint8)
    pts, tangents, _ = pitch_line_points(0.25)
    normal = np.c_[-tangents[:, 1], tangents[:, 0]]
    corners = [
        pts + a * 0.15 * tangents + b * 0.06 * normal
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    quads = np.stack([project(G, c) for c in corners], axis=1)
    near = (np.abs(quads) < 5000).all(axis=(1, 2))
    for q in quads[near]:
        cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), (235, 235, 235), cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def visible_grid(G):
    gx, gy = np.meshgrid(np.linspace(2, LENGTH - 2, 25), np.linspace(2, WIDTH - 2, 15))
    grid = np.c_[gx.ravel(), gy.ravel()]
    uv = project(G, grid)
    return grid[(uv > 0).all(axis=1) & (uv[:, 0] < SIZE[1]) & (uv[:, 1] < SIZE[0])]


def position_error(G, G_true):
    """Metres of error over the visible pitch when G is used instead of the truth."""
    grid = visible_grid(G_true)
    return np.linalg.norm(project(np.linalg.inv(G), project(G_true, grid)) - grid, axis=1)


@pytest.fixture(scope="module")
def scene():
    G = camera()
    return G, draw_pitch(G)


# --------------------------------------------------------------------------- DLT


def test_dlt_recovers_a_known_homography():
    G = camera(pan=8)
    pts = np.random.default_rng(0).uniform([0, 0], [LENGTH, WIDTH], (12, 2))
    np.testing.assert_allclose(dlt(pts, project(G, pts)), G, rtol=1e-6, atol=1e-9)


def test_round_trip_pixels_to_metres():
    G = camera()
    pts = np.array([[0.0, 0], [105, 0], [52.5, 34], [16.5, 54.16]])
    np.testing.assert_allclose(project(np.linalg.inv(G), project(G, pts)), pts, atol=1e-8)


def test_dlt_agrees_with_opencv_on_noisy_points():
    G, rng = camera(), np.random.default_rng(1)
    pts = rng.uniform([20, 0], [85, WIDTH], (40, 2))
    uv = project(G, pts) + rng.normal(0, 1, (40, 2))
    ours, theirs = dlt(pts, uv), cv2.findHomography(pts, uv, 0)[0]
    # Not identical: OpenCV polishes its DLT by minimising the pixel error afterwards.
    assert np.abs(project(ours, pts) - project(theirs, pts)).max() < 0.5


def test_hartley_normalisation():
    pts = np.random.default_rng(2).uniform(0, 1920, (30, 2))
    n = project(normalising_transform(pts), pts)
    np.testing.assert_allclose(n.mean(axis=0), 0, atol=1e-12)
    assert np.linalg.norm(n, axis=1).mean() == pytest.approx(np.sqrt(2))


def test_dlt_rejects_bad_input():
    square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    with pytest.raises(ValueError, match="at least 4"):
        dlt(square[:3], square[:3])
    line = np.c_[np.arange(6.0), 2 * np.arange(6.0)]
    with pytest.raises(ValueError, match="degenerate"):
        dlt(line, line + 1)


def test_four_points_always_look_perfect():
    # Why the plain reprojection error is not enough: a 10 px misclick is invisible.
    G = camera()
    pts = np.array([[20.0, 10], [85, 10], [80, 60], [25, 60]])
    uv = project(G, pts)
    uv[0] += 10
    assert reprojection_error(dlt(pts, uv), pts, uv)["px"].max() < 1e-6


def test_leave_one_out_is_larger_than_fit_error():
    G, rng = camera(), np.random.default_rng(3)
    pts = rng.uniform([20, 0], [85, WIDTH], (10, 2))
    uv = project(G, pts) + rng.normal(0, 2, (10, 2))
    fit = reprojection_error(dlt(pts, uv), pts, uv)["px"]
    assert (leave_one_out_error(pts, uv)["px"] > fit).all()


# --------------------------------------------------------------------------- pitch model


def test_keypoints_lie_on_painted_lines():
    lines, _, _ = pitch_line_points(0.05)
    for name, p in pitch_keypoints().items():
        assert np.linalg.norm(lines - p, axis=1).min() < 0.05, name


def test_tangents_are_unit_length():
    _, t, _ = pitch_line_points()
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1)


# --------------------------------------------------------------------------- refinement


def test_refinement_fixes_rough_clicks(scene):
    G, img = scene
    names = ["halfway_far", "circle_far", "circle_near", "left_box_far", "right_box_far"]
    kp = pitch_keypoints()
    pts = np.array([kp[n] for n in names])
    rng = np.random.default_rng(4)
    rough = dlt(pts, project(G, pts) + rng.normal(0, 3, (len(pts), 2)))
    fit = refine_to_lines(img, rough)
    before, after = position_error(rough, G), position_error(fit.G, G)
    assert after.max() < 0.1
    assert after.mean() < before.mean() / 5
    assert fit.rms_px < 1


def test_line_outside_the_normal_search_is_found(scene):
    # Near touchline about 35 px off while the far side stays put. This happened on the real clip:
    # the line was never seen, the fit ignored it, and the score looked fine.
    G, img = scene
    kp = pitch_keypoints()
    far = np.array([kp[n] for n in ("left_box_far", "right_box_far", "circle_far")])
    near = np.array([[30.0, WIDTH], [75.0, WIDTH]])
    pts = np.vstack([far, near])
    uv = project(G, pts)
    uv[3:, 1] -= 35
    bent = dlt(pts, uv)

    lines = pitch_line_points()
    near_id = lines[2][lines[0][:, 1] == WIDTH][0]
    idx = find_paint(img, bent, lines[0], lines[1], 14)[0]
    assert missing_lines(img.shape, bent, lines, idx)[near_id]

    def near_error(fit):
        return np.abs(project(fit.G, near) - project(G, near)).max()

    without = near_error(refine_to_lines(img, bent, searches=(14,), wide=0))
    default = near_error(refine_to_lines(img, bent, searches=(14,)))
    assert default < without / 3
    assert position_error(refine_to_lines(img, bent).G, G).max() < 0.1


def test_score_counts_lines_that_do_not_fit(scene):
    G, img = scene
    shift = np.array([[1, 0, 0], [0, 1, 8.0], [0, 0, 1]])
    good = measure_fit(img, G, pitch_line_points())
    bad = measure_fit(img, shift @ G, pitch_line_points())
    assert good.rms_px < 0.7
    assert bad.rms_px > 4


def test_image_without_lines_raises():
    with pytest.raises(ValueError, match="line points"):
        refine_to_lines(np.full((*SIZE, 3), (60, 140, 80), dtype=np.uint8), camera())


# --------------------------------------------------------------------------- whole clip


def test_panning_camera_is_followed(tmp_path):
    path = str(tmp_path / "pan.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, SIZE[::-1])
    truth = [camera(pan=0.15 * k, focal=1500 + 4 * k) for k in range(6)]
    for G in truth:
        w.write(draw_pitch(G))
    w.release()
    calib = calibrate_clip(path, truth[0], n_frames=6)
    assert calib["frame"].tolist() == list(range(6))
    for G, row in zip(truth, calib[H_COLUMNS].to_numpy(), strict=True):
        assert position_error(np.linalg.inv(row.reshape(3, 3)), G).max() < 0.15


def test_to_pitch_flags_people_off_the_pitch():
    G = camera()
    where = np.array([[52.5, 34], [52.5, 72], [-0.5, 34]])  # centre, dugout, just over the line
    uv = project(G, where)
    H = np.linalg.inv(G).ravel()
    calib = pd.DataFrame([[0, *H]], columns=["frame", *H_COLUMNS])
    t = pd.DataFrame({"frame": [0, 0, 0, 1], "foot_x": [*uv[:, 0], 5], "foot_y": [*uv[:, 1], 5]})
    out = to_pitch(t, calib)
    np.testing.assert_allclose(out[["pitch_x", "pitch_y"]].to_numpy()[:3], where, atol=1e-6)
    assert out["on_pitch"].tolist() == [True, False, True, False]
    assert np.isnan(out["pitch_x"].iloc[3])  # frame 1 has no homography


def test_unknown_keypoint_name_raises(tmp_path):
    f = tmp_path / "k.csv"
    f.write_text("frame,name,u,v\n0,middle_thing,1,2\n")
    with pytest.raises(ValueError, match="unknown keypoint"):
        load_keypoints(f)
