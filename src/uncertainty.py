"""Day 6: how pixel noise in the calibration becomes position error and then speed error.

Two independent ways to get the same number:

* **Delta method** (first order): J = d(position) / d(pixels), so Cov(position) = sigma^2 J J^T.
* **Monte Carlo**: move the clicked points at random, refit the homography, measure again.

The time structure of the noise matters as much as its size. A velocity is a weighted sum of
positions, v = sum_i w_i p_i, so its error is sum_i w_i J_i e_i and

    Cov(v) = sigma^2 * sum_ij w_i w_j rho^|i-j| J_i J_j^T

``rho`` is the correlation of the pixel noise between neighbouring frames. rho = 0 is fresh noise in
every frame. rho = 1 is one mistake that stays for the whole clip: it moves every position by
almost the same amount, and that nearly cancels when we take a difference.

    python -m src.uncertainty --keypoints calibration/clip_keypoints.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.homography import LENGTH, WIDTH, dlt, load_keypoints, normalising_transform, project
from src.metrics import KMH, WINDOW_S, savgol_weights, window_frames

IMAGE_SIZE = (1920, 1080)


# ---------------------------------------------------------------------------
# Delta method
# ---------------------------------------------------------------------------


def pixel_jacobian(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """d(pitch x, y) / d(pixel u, v) at each pixel, shape (M, 2, 2). H maps image to pitch.

    With x = a / c, where a and c are linear in (u, v): dx/du = (H11 - x H31) / c, and so on.
    """
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    c = np.c_[uv, np.ones(len(uv))] @ H[2]
    xy = project(H, uv)
    return (H[None, :2, :2] - xy[:, :, None] * H[None, 2:, :2]) / c[:, None, None]


def keypoint_jacobian(
    pitch: np.ndarray, image: np.ndarray, uv: np.ndarray, eps: float = 0.01
) -> np.ndarray:
    """d(pitch x, y) / d(clicked pixels), shape (M, 2, 2n) for n clicked points.

    Central differences through the whole DLT: nudge one coordinate of one click, refit, project.
    """
    image = np.asarray(image, dtype=float)
    nudged = np.repeat(image[None], 4 * len(image), axis=0)
    k = np.arange(2 * len(image))
    nudged[2 * k, k // 2, k % 2] += eps
    nudged[2 * k + 1, k // 2, k % 2] -= eps
    p = project_many(np.linalg.inv(dlt_many(pitch, nudged)), uv)  # (4n, M, 2)
    return np.moveaxis((p[0::2] - p[1::2]) / (2 * eps), 0, -1)


def position_cov(jac: np.ndarray, sigma_px: float) -> np.ndarray:
    """sigma^2 J J^T, shape (..., 2, 2), in square metres."""
    return sigma_px**2 * jac @ np.swapaxes(jac, -1, -2)


def correlation(n: int, rho: float) -> np.ndarray:
    """R_ij = rho^|i-j|: noise that forgets its past by a factor rho each frame."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must be between 0 and 1")
    i = np.arange(n)
    return float(rho) ** np.abs(i[:, None] - i[None])


def velocity_cov(
    jac_path: np.ndarray, weights: np.ndarray, sigma_px: float, rho: float
) -> np.ndarray:
    """Covariance of a filtered velocity, shape (..., 2, 2), in (m/s)^2.

    ``jac_path`` has shape (..., T, 2, K): the Jacobian at each of the T positions in the window.
    """
    jac_path = np.asarray(jac_path)
    L = np.linalg.cholesky(correlation(len(weights), min(rho, 1 - 1e-12)))
    # rows of (L^T diag(w)) J are independent unit noises, so the covariance is a plain sum
    B = np.einsum("ti,t,...tdk->...dik", L, weights, jac_path)
    B = B.reshape(*B.shape[:-2], -1)
    return sigma_px**2 * B @ np.swapaxes(B, -1, -2)


def correlated_gain(weights: np.ndarray, rho: float) -> float:
    """Noise gain sqrt(w^T R w) for correlated noise. rho = 0 gives ``metrics.noise_gain``."""
    w = np.asarray(weights)
    return float(np.sqrt(max(w @ correlation(len(w), rho) @ w, 0.0)))


def speed_sigma(cov: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Std of |v|: the part of the velocity error that lies along the direction of movement.

    First order, so only valid when the speed is well above its own error. A player who stands
    still has no direction, and noise can only push the measured speed up.
    """
    velocity = np.asarray(velocity, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = velocity / np.linalg.norm(velocity, axis=-1, keepdims=True)
    return np.sqrt(np.einsum("...i,...ij,...j->...", u, cov, u))


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def dlt_many(pitch: np.ndarray, images: np.ndarray) -> np.ndarray:
    """``homography.dlt(pitch, image)`` for a stack of images, shape (N, n, 2) -> (N, 3, 3)."""
    pitch, images = np.asarray(pitch, dtype=float), np.asarray(images, dtype=float)
    dlt(pitch, images[0])  # raises if the points are degenerate
    Ts = normalising_transform(pitch)
    x, y = project(Ts, pitch).T
    c = images.mean(axis=1, keepdims=True)
    s = np.sqrt(2) / np.linalg.norm(images - c, axis=2).mean(axis=1)
    u, v = np.moveaxis((images - c) * s[:, None, None], 2, 0)
    x, y = np.broadcast_to(x, u.shape), np.broadcast_to(y, u.shape)
    o, i = np.zeros_like(x), np.ones_like(x)
    A = np.concatenate(
        [
            np.stack([-x, -y, -i, o, o, o, u * x, u * y, u], axis=-1),
            np.stack([o, o, o, -x, -y, -i, v * x, v * y, v], axis=-1),
        ],
        axis=1,
    )
    # smallest eigenvector of A^T A = smallest right singular vector of A, and much faster
    m = np.linalg.eigh(np.swapaxes(A, 1, 2) @ A)[1][:, :, 0].reshape(-1, 3, 3)
    undo = np.zeros((len(images), 3, 3))
    undo[:, 0, 0] = undo[:, 1, 1] = 1 / s
    undo[:, :2, 2] = c[:, 0]
    undo[:, 2, 2] = 1
    G = undo @ m @ Ts
    return G / G[:, 2:, 2:]


def project_many(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """``homography.project`` for a stack of matrices: (N, 3, 3) and (P, 2) -> (N, P, 2)."""
    pts = np.asarray(pts, dtype=float)
    p = np.concatenate([pts, np.ones((*pts.shape[:-1], 1))], axis=-1) @ np.swapaxes(M, -1, -2)
    return p[..., :2] / p[..., 2:]


def ar1_noise(rng: np.random.Generator, n: int, shape: tuple, rho: float) -> np.ndarray:
    """Unit-variance noise over ``n`` frames, correlated by rho per frame. Shape (n, *shape)."""
    e = rng.standard_normal((n, *shape))
    for t in range(1, n):
        e[t] = rho * e[t - 1] + np.sqrt(1 - rho**2) * e[t]
    return e


def monte_carlo(
    pitch: np.ndarray,
    image: np.ndarray,
    xy: np.ndarray,
    velocity: np.ndarray,
    weights: np.ndarray,
    fps: float,
    sigma_px: float,
    rho: float,
    trials: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Errors when only the clicked points are noisy.

    Players run past ``xy`` (M, 2) in a straight line at ``velocity`` (M, 2), in metres and m/s.
    Returns position errors in the middle frame and velocity errors, each (trials, M, 2).
    """
    rng = np.random.default_rng(seed)
    G = dlt(pitch, image)
    xy, velocity = np.asarray(xy, dtype=float), np.asarray(velocity, dtype=float)
    T = len(weights)
    noise = sigma_px * ar1_noise(rng, T, (trials, *np.shape(image)), rho)
    v_hat = np.zeros((trials, *xy.shape))
    for t in range(T):
        here = xy + velocity * (t - T // 2) / fps
        seen = project_many(np.linalg.inv(dlt_many(pitch, image + noise[t])), project(G, here))
        v_hat += weights[t] * seen
        if t == T // 2:
            position_error = seen - here
    return position_error, v_hat - velocity


def path_jacobian(
    pitch: np.ndarray, image: np.ndarray, xy: np.ndarray, velocity: np.ndarray, T: int, fps: float
) -> np.ndarray:
    """``keypoint_jacobian`` along the same straight runs as ``monte_carlo``: (M, T, 2, 2n)."""
    G = dlt(pitch, image)
    steps = (np.arange(T) - T // 2) / fps
    paths = np.asarray(xy)[:, None] + np.asarray(velocity)[:, None] * steps[None, :, None]
    jac = keypoint_jacobian(pitch, image, project(G, paths.reshape(-1, 2)))
    return jac.reshape(len(paths), T, 2, -1)


# ---------------------------------------------------------------------------
# Study over the pitch
# ---------------------------------------------------------------------------


def visible_grid(G: np.ndarray, step: float = 3.0, size: tuple = IMAGE_SIZE) -> np.ndarray:
    """Pitch positions every ``step`` metres that the camera can see."""
    x, y = np.arange(step / 2, LENGTH, step), np.arange(step / 2, WIDTH, step)
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    uv = project(G, xy)
    ahead = np.c_[xy, np.ones(len(xy))] @ G[2] > 0
    return xy[ahead & (uv >= 0).all(axis=1) & (uv < size).all(axis=1)]


def pitch_study(
    pitch: np.ndarray,
    image: np.ndarray,
    sigma_px: float,
    rhos: tuple,
    speed: float,
    fps: float,
    trials: int = 1000,
) -> pd.DataFrame:
    """Error at each visible grid point, by both methods. Speed errors are in km/h.

    A quarter of the runs go in each direction (+x, -x, +y, -y); the table holds the RMS over them.
    """
    G = dlt(pitch, image)
    grid = visible_grid(G)
    w = savgol_weights(window_frames(WINDOW_S, fps), fps)
    heading = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    xy = np.repeat(grid, 4, axis=0)
    v = np.tile(heading, (len(grid), 1)) * speed
    jac = path_jacobian(pitch, image, xy, v, len(w), fps)
    cov = position_cov(jac[::4, len(w) // 2], sigma_px)
    out = {"x": grid[:, 0], "y": grid[:, 1], "pos_delta": np.sqrt(np.trace(cov, axis1=1, axis2=2))}
    nearest = np.linalg.norm(grid[:, None] - np.asarray(pitch)[None], axis=2).min(axis=1)
    out["to_keypoint"] = nearest
    for rho in rhos:
        ep, ev = monte_carlo(pitch, image, xy, v, w, fps, sigma_px, rho, trials)
        out["pos_mc"] = np.sqrt((ep[:, ::4] ** 2).sum(axis=2).mean(axis=0))
        speed_error = np.linalg.norm(v + ev, axis=2) - speed
        mc = np.sqrt((speed_error**2).mean(axis=0).reshape(-1, 4).mean(axis=1))
        delta = speed_sigma(velocity_cov(jac, w, sigma_px, rho), v)
        out[f"speed_mc_{rho:g}"] = mc * KMH
        out[f"speed_delta_{rho:g}"] = np.sqrt((delta**2).reshape(-1, 4).mean(axis=1)) * KMH
    return pd.DataFrame(out)


KEYPOINT_SETS = {
    "all clicks": None,
    "6 spread out": [
        "left_corner_far",
        "left_box_goal_far",
        "left_arc_near",
        "halfway_far",
        "circle_near",
        "halfway_near",
    ],
    "4 spread out": ["left_corner_far", "left_arc_near", "halfway_far", "halfway_near"],
    "6 around the left box": [
        "left_corner_far",
        "left_box_goal_far",
        "left_box_far",
        "left_six_far",
        "left_arc_far",
        "left_arc_near",
    ],
}


def keypoint_ablation(
    pitch: np.ndarray,
    image: np.ndarray,
    names: list[str],
    sigma_px: float,
    speed: float,
    fps: float,
    trials: int = 1000,
) -> pd.DataFrame:
    """The same noise with fewer clicks, or badly placed ones. Same positions for every set."""
    grid = visible_grid(dlt(pitch, image))
    w = savgol_weights(window_frames(WINDOW_S, fps), fps)
    v = np.tile([speed, 0.0], (len(grid), 1))
    rows = []
    for name, keep in KEYPOINT_SETS.items():
        if keep and not set(keep) <= set(names):
            continue
        k = [names.index(q) for q in keep] if keep else list(range(len(names)))
        # points exactly on the full model, so that only the choice of points changes
        clicks = project(dlt(pitch, image), pitch[k])
        ep, ev = monte_carlo(pitch[k], clicks, grid, v, w, fps, sigma_px, 0.0, trials)
        # medians over trials: a bad set can blow up now and then, which would rule a mean
        position = np.median(np.linalg.norm(ep, axis=2), axis=0)
        velocity = np.median(np.abs(np.linalg.norm(v + ev, axis=2) - speed), axis=0) * KMH
        rows.append(
            {
                "clicks": name,
                "n": len(k),
                "position_m": np.median(position),
                "position_m_worst10": np.quantile(position, 0.9),
                "speed_kmh": np.median(velocity),
                "speed_kmh_worst10": np.quantile(velocity, 0.9),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibration noise to speed error, over the pitch.")
    p.add_argument("--keypoints", required=True, help="CSV with frame,name,u,v")
    p.add_argument("--sigma", type=float, default=2.0, help="click noise per axis, in pixels")
    p.add_argument("--speed", type=float, default=5.0, help="true player speed in m/s")
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)

    pitch, image, _, names = load_keypoints(args.keypoints)
    rhos = (0.0, 0.9, 1.0)
    study = pitch_study(pitch, image, args.sigma, rhos, args.speed, args.fps, args.trials)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study.to_csv(out_dir / "calibration_noise_map.csv", index=False)
    print(f"{len(names)} clicks, {args.sigma:g} px noise, {len(study)} pitch positions")
    print(study.drop(columns=["x", "y"]).quantile([0.1, 0.5, 0.9]).T.round(3).to_string())
    ablation = keypoint_ablation(pitch, image, names, args.sigma, args.speed, args.fps, args.trials)
    ablation.to_csv(out_dir / "keypoint_ablation.csv", index=False)
    print(ablation.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
