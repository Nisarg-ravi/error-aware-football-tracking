"""Noise propagation tests: the delta method against brute force, on a synthetic camera."""

import numpy as np
import pytest

from src.homography import dlt, project
from src.metrics import noise_gain, savgol_weights
from src.uncertainty import (
    ar1_noise,
    correlated_gain,
    dlt_many,
    keypoint_jacobian,
    monte_carlo,
    path_jacobian,
    pixel_jacobian,
    position_cov,
    project_many,
    speed_sigma,
    velocity_cov,
)

FPS = 25.0
# the depth term falls with y: y = 0 is the far touchline, as in our clip
G = np.array([[12.0, 3.0, 200.0], [0.5, 5.0, 250.0], [0.0002, -0.006, 1.0]])
PITCH = np.array([[5, 5], [60, 4], [35, 34], [8, 60], [62, 63], [20, 20]], dtype=float)
IMAGE = project(G, PITCH)
W = savgol_weights(15, FPS)


def test_batched_dlt_and_projection_match_the_plain_ones():
    images = IMAGE + np.random.default_rng(0).normal(0, 2, (5, *IMAGE.shape))
    many = dlt_many(PITCH, images)
    for M, image in zip(many, images, strict=True):
        np.testing.assert_allclose(M, dlt(PITCH, image), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(project_many(many, PITCH)[2], project(many[2], PITCH))


def test_pixel_jacobian_matches_finite_differences():
    H, uv, eps = np.linalg.inv(G), np.array([[700.0, 420.0]]), 1e-4
    numeric = [(project(H, uv + d) - project(H, uv - d))[0] / (2 * eps) for d in np.eye(2) * eps]
    np.testing.assert_allclose(pixel_jacobian(H, uv)[0], np.array(numeric).T, rtol=1e-6)


def test_moving_every_click_together_moves_the_image():
    # shifting all clicks by d is the same as shifting the query pixel by -d
    uv = project(G, [[30.0, 30.0]])
    J = keypoint_jacobian(PITCH, IMAGE, uv)[0]
    np.testing.assert_allclose(
        J[:, 0::2].sum(axis=1), -pixel_jacobian(np.linalg.inv(G), uv)[0, :, 0], rtol=1e-4
    )


def test_correlated_gain_limits():
    assert correlated_gain(W, 0.0) == pytest.approx(noise_gain(W))
    assert correlated_gain(W, 1.0) == pytest.approx(0.0, abs=1e-9)  # a constant offset cancels
    assert correlated_gain(W, 0.7) > noise_gain(W)  # slow noise is the hard case


def test_velocity_cov_reduces_to_gain_times_position_cov():
    J = np.random.default_rng(1).normal(size=(2, 4))
    path = np.repeat(J[None], len(W), axis=0)
    for rho in (0.0, 0.7):
        expected = correlated_gain(W, rho) ** 2 * position_cov(J, 1.5)
        np.testing.assert_allclose(velocity_cov(path, W, 1.5, rho), expected, rtol=1e-9)


@pytest.mark.parametrize("rho", [0.0, 0.8, 1.0])
def test_delta_method_agrees_with_monte_carlo(rho):
    xy, v = np.array([[30.0, 15.0], [45.0, 50.0]]), np.array([[5.0, 0.0], [0.0, -5.0]])
    ep, ev = monte_carlo(PITCH, IMAGE, xy, v, W, FPS, 1.0, rho, trials=4000)
    jac = path_jacobian(PITCH, IMAGE, xy, v, len(W), FPS)
    np.testing.assert_allclose(
        np.sqrt((ep**2).mean(axis=0)),
        np.sqrt(np.diagonal(position_cov(jac[:, 7], 1.0), axis1=1, axis2=2)),
        rtol=0.06,
    )
    np.testing.assert_allclose(
        np.linalg.norm(v + ev, axis=2).std(axis=0),
        speed_sigma(velocity_cov(jac, W, 1.0, rho), v),
        rtol=0.06,
    )


def test_ar1_noise_has_the_asked_size_and_correlation():
    e = ar1_noise(np.random.default_rng(2), 10, (40000,), 0.7)
    np.testing.assert_allclose(e.std(axis=1), 1.0, atol=0.02)
    assert (e[4] * e[6]).mean() == pytest.approx(0.49, abs=0.02)


def test_far_side_is_worse_than_near_side():
    H = np.linalg.inv(G)
    far, near = position_cov(pixel_jacobian(H, project(G, [[30.0, 5.0], [30.0, 60.0]])), 1.0)
    assert np.trace(far) > np.trace(near)
