"""Team split tests on painted shirts with known colours. No model, no video, no network."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src.teams import (
    OTHER,
    assign_teams,
    extract_features,
    find_team_switches,
    fit_teams,
    nearest_team,
    shirt_feature,
    torso_crop,
)

GRASS, WHITE, BLUE, YELLOW = (60, 140, 80), (245, 245, 245), (120, 60, 30), (0, 230, 240)


def patch(colour, h=20, w=10):
    return np.full((h, w, 3), colour, dtype=np.uint8)


def noisy(colour, n, rng, sd=0.03):
    return shirt_feature(patch(colour)) + rng.normal(0, sd, (n, 3))


def table(track_id, n):
    return pd.DataFrame({"frame": np.arange(n), "track_id": track_id})


def test_torso_crop_region():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[70:100, 110:130] = 255  # 20-50% of the height, middle half of the width
    crop = torso_crop(img, np.array([100, 50, 140, 150]))
    assert crop.shape == (30, 20, 3)
    assert (crop == 255).all()


def test_crop_outside_the_image_gives_nan():
    crop = torso_crop(np.zeros((50, 50, 3), dtype=np.uint8), np.array([-40, -40, -10, -5]))
    assert np.isnan(shirt_feature(crop)).all()


def test_grass_pixels_are_ignored():
    mixed = np.vstack([patch(GRASS, h=30), patch(WHITE, h=10)])  # 75% grass
    np.testing.assert_allclose(shirt_feature(mixed), shirt_feature(patch(WHITE)))
    assert np.isnan(shirt_feature(patch(GRASS))).all()


def test_red_hue_wraps_around():
    # Hue 1 and 179 (of 180) are nearly the same red but 178 apart as numbers.
    reds = [cv2.cvtColor(np.uint8([[[h, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0] for h in (1, 179)]
    a, b = (shirt_feature(patch(r)) for r in reds)
    assert np.linalg.norm(a - b) < 0.1


def test_two_teams_and_a_referee():
    rng = np.random.default_rng(0)
    x = np.vstack([noisy(BLUE, 200, rng), noisy(WHITE, 200, rng), noisy(YELLOW, 40, rng)])
    centres = fit_teams(x)
    # The referee falls in one of the KMeans groups but must not move that centre much.
    np.testing.assert_allclose(centres[0], shirt_feature(patch(BLUE)), atol=0.05)
    np.testing.assert_allclose(centres[1], shirt_feature(patch(WHITE)), atol=0.05)
    team = nearest_team(x, centres)
    assert (team[:200] == 0).mean() > 0.99
    assert (team[200:400] == 1).mean() > 0.99
    assert (team[400:] == OTHER).all()


def test_nan_features_are_other():
    centres = np.array([[0.0, 0, 0], [0, 0, 1]])
    assert nearest_team(np.full((1, 3), np.nan), centres).tolist() == [OTHER]


def test_short_occlusion_does_not_flip_the_label():
    rng = np.random.default_rng(1)
    x = noisy(BLUE, 60, rng)
    x[30:35] = shirt_feature(patch(WHITE))  # five frames behind a white player
    x[40] = np.nan
    centres = np.array([shirt_feature(patch(c)) for c in (BLUE, WHITE)])
    assert (assign_teams(table(1, 60), x, centres)["team"] == 0).all()


def test_id_switch_between_teams_is_found():
    rng = np.random.default_rng(2)
    x = np.vstack([noisy(BLUE, 60, rng), noisy(WHITE, 60, rng), noisy(WHITE, 120, rng)])
    t = pd.concat([table(8, 120), table(9, 120)], ignore_index=True)
    order = rng.permutation(len(t))  # row order must not matter
    out = assign_teams(t.iloc[order], x[order])
    s = find_team_switches(out)
    assert s["track_id"].tolist() == [8]
    assert s["team_before"].tolist() == [0]
    assert abs(s["first_after"].iloc[0] - 60) <= 2


def test_extract_features_keeps_row_order(tmp_path):
    path = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (200, 100))
    for _ in range(2):
        img = np.full((100, 200, 3), GRASS, dtype=np.uint8)
        img[10:90, 20:60], img[10:90, 120:160] = BLUE, WHITE
        w.write(img)
    w.release()
    blue, white = (20, 10, 60, 90), (120, 10, 160, 90)
    t = pd.DataFrame([white, blue, blue, white], columns=["x1", "y1", "x2", "y2"])
    t["frame"] = [1, 1, 0, 0]
    v = extract_features(path, t)[:, 2]
    assert v[0] > 0.9 and v[3] > 0.9
    assert v[1] < 0.6 and v[2] < 0.6


def test_missing_video_raises():
    with pytest.raises(FileNotFoundError):
        extract_features("nope.mp4", table(1, 1).assign(x1=0, y1=0, x2=1, y2=1))
