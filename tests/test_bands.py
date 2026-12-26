import numpy as np
import pandas as pd
import pytest

from src.bands import (
    FOOT_RHO,
    TERMS,
    band_sigma,
    band_terms,
    coverage_interval,
    fit_band,
    held_out_sigma,
    homographies_from_rows,
    is_reliable,
    outside_hull_px,
)
from src.eval import coverage
from src.homography import H_COLUMNS, dlt, project
from src.metrics import add_speeds, savgol_weights
from src.uncertainty import pixel_jacobian, speed_sigma, velocity_cov

PITCH = np.array([[0, 0], [52.5, 0], [52.5, 68], [16.5, 13.84], [52.5, 34], [16.5, 54.16]])
IMAGE = np.array([[263, 271], [1322, 290], [1375, 1102], [473, 331], [1335, 489], [150, 790]])
G = dlt(PITCH, IMAGE)
H = np.linalg.inv(G)


def runner(n: int = 40, height=lambda i: 80.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One player running at 5 m/s, seen through a fixed camera."""
    xy = np.c_[30 + 0.2 * np.arange(n), np.full(n, 30.0)]
    uv = project(G, xy)
    h = np.array([height(i) for i in range(n)])
    df = pd.DataFrame(
        {"frame": np.arange(n), "track_id": 1, "team": 0, "on_pitch": True,
         "x1": uv[:, 0] - 15, "x2": uv[:, 0] + 15, "y1": uv[:, 1] - h, "y2": uv[:, 1],
         "foot_x": uv[:, 0], "foot_y": uv[:, 1], "pitch_x": xy[:, 0], "pitch_y": xy[:, 1]}
    )  # fmt: skip
    calib = pd.DataFrame([[i, *H.ravel()] for i in range(n)], columns=["frame", *H_COLUMNS])
    calib["rms_px"] = 2.0
    return add_speeds(df, 25.0), calib


def test_pixel_term_agrees_with_the_full_window_formula():
    speeds, calib = runner()
    terms = band_terms(speeds, calib)
    path = pixel_jacobian(H, speeds.loc[13:27, ["foot_x", "foot_y"]].to_numpy())
    cov = velocity_cov(path, savgol_weights(15, 25.0), 1.0, FOOT_RHO)
    full = speed_sigma(cov, speeds.loc[20, ["vx", "vy"]].to_numpy(dtype=float))
    assert terms.loc[20, "pixel"] == pytest.approx(full, rel=0.02)


def test_terms_are_blank_exactly_where_speed_is_blank():
    speeds, calib = runner()
    terms = band_terms(speeds, calib)
    assert (terms["pixel"].isna() == speeds["speed"].isna()).all()


def test_growing_box_widens_the_band():
    steady, calib = runner()
    growing, _ = runner(height=lambda i: 80 + 2.0 * max(i - 20, 0))
    k = np.ones(len(TERMS))
    a, b = band_terms(steady, calib), band_terms(growing, calib)
    assert a.loc[20, "slide"] == pytest.approx(0, abs=1e-9)
    assert band_sigma(b, k)[25] > band_sigma(a, k)[25]


def test_outside_distance_is_zero_inside_and_grows_outside():
    inside, outside = project(G, np.array([[30.0, 34.0]]))[0], [1900.0, 500.0]
    d = outside_hull_px(G, np.array([inside, outside, [1910.0, 500.0]]))
    assert d[0] == 0
    assert 0 <= d[1] <= d[2]


def synthetic(rng: np.random.Generator, n: int = 20000) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.DataFrame(rng.uniform(0.1, 2, (n, len(TERMS))), columns=TERMS).assign(floor=1.0)
    true = band_sigma(df, np.array([0.2, 0.6, 0.3, 0.2, 0.15]))
    df["error"] = rng.normal(0, true)
    df["clip"], df["frame"] = np.arange(n) % 8, np.arange(n)
    return df, true


def test_fit_recovers_a_known_sigma():
    df, true = synthetic(np.random.default_rng(0))
    sigma = band_sigma(df, fit_band(df, df["error"]))
    assert np.median(np.abs(sigma / true - 1)) < 0.05


def test_held_out_band_covers_68_percent_of_known_noise():
    df, _ = synthetic(np.random.default_rng(1))
    df["sigma"] = held_out_sigma(df)
    assert coverage(df["error"], df["sigma"]) == pytest.approx(0.683, abs=0.02)
    low, high = coverage_interval(df, "sigma")
    assert low < 0.683 < high


def test_held_out_sigma_does_not_look_at_its_own_clip():
    df, _ = synthetic(np.random.default_rng(2), 4000)
    before = held_out_sigma(df)
    test = (df["clip"] == 3).to_numpy()
    df.loc[test, "error"] *= 50
    after = held_out_sigma(df)
    np.testing.assert_allclose(after[test], before[test])
    assert not np.allclose(after[~test], before[~test])


def test_homography_comes_back_from_the_rows():
    xy = np.random.default_rng(3).uniform([5, 5], [50, 60], (12, 2))
    uv = project(G, xy)
    scale = np.sqrt(np.abs(np.linalg.det(pixel_jacobian(H, uv))))
    df = pd.DataFrame(np.c_[uv, xy], columns=["foot_x", "foot_y", "pitch_x", "pitch_y"])
    df = df.assign(frame=7, m_per_px=scale)
    got = homographies_from_rows(df)[H_COLUMNS].to_numpy()[0].reshape(3, 3)
    np.testing.assert_allclose(project(got, uv), xy, atol=1e-6)
    assert homographies_from_rows(df.assign(m_per_px=2 * scale)).empty


def test_reliable_needs_a_narrow_band_and_a_good_line_fit():
    sigma, line_error = [0.5, 2.0, 0.5, np.nan, 0.5], [2.0, 2.0, 8.0, 2.0, np.nan]
    assert is_reliable(sigma, line_error).tolist() == [True, False, False, False, False]
