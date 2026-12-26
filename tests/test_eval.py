import numpy as np
import pytest

from src.eval import coverage, depth_band, speed_errors
from src.metrica import FPS, WINDOW_S, Noise, add_truth, bands, film
from src.metrics import add_speeds
from tests.test_uncertainty import IMAGE, PITCH


def test_speed_errors_in_kmh_and_blanks_left_out():
    e = speed_errors([2.0, 5.0, np.nan], [1.0, 6.0, 3.0])
    assert e["n"] == 2
    assert e["mae"] == pytest.approx(3.6) and e["rmse"] == pytest.approx(3.6)
    assert e["bias"] == pytest.approx(0.0)


def test_coverage_of_gaussian_errors_is_68_and_95_percent():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.5, 3, 50000)
    error = rng.normal(0, sigma)
    assert coverage(error, sigma, 1) == pytest.approx(0.683, abs=0.01)
    assert coverage(error, sigma, 2) == pytest.approx(0.954, abs=0.01)
    assert coverage(error, sigma / 2, 1) < 0.4  # a band that is too narrow gets caught


def test_depth_band():
    assert list(depth_band([1, 34, 67])) == ["far", "middle", "near"]


def runners(speed=6.0, n=60, frames=60):
    """One clip, many players running along x in the middle of the picture."""
    t = np.arange(frames) / FPS
    y = np.linspace(15, 50, n)
    return np.stack([15 + speed * np.tile(t, (n, 1)).T, np.tile(y, (frames, 1))], axis=-1)[None]


def test_without_noise_the_virtual_camera_gives_the_true_speed():
    clips = runners()
    table = film(clips, PITCH, IMAGE, Noise("none", 0, 0, 0, 1))
    df = add_truth(add_speeds(table, FPS), clips, WINDOW_S)
    assert len(df) > 1000
    np.testing.assert_allclose(df[["speed", "clean_speed", "true_speed"]], 6.0, rtol=1e-6)


def test_full_band_covers_and_naive_band_does_not_when_noise_is_correlated():
    noise, clips = Noise("test", 1.0, 0.7, 0.0, 1.0), runners(n=400)
    df = add_truth(add_speeds(film(clips, PITCH, IMAGE, noise), FPS), clips, WINDOW_S)
    df = bands(df[df["frame"] % 15 == 0], clips, PITCH, IMAGE, noise)
    error = df["speed"] - df["clean_speed"]
    assert coverage(error, df["sigma_full"]) == pytest.approx(0.683, abs=0.05)
    assert coverage(error, df["sigma_naive"]) < 0.6
