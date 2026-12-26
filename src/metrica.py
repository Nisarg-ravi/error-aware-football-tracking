"""Day 6: a check where the truth and the noise are both known.

Metrica's open tracking data (https://github.com/metrica-sports/sample-data) gives real player
paths at 25 fps. We film them with a virtual camera, the frame-0 calibration of our own clip, add
pixel noise of a size and correlation that *we* choose, and run the normal Day 5 speed code. So any
error comes from the noise we put in or from the smoothing, and the bands can be marked fairly.

What this cannot show is whether the noise we chose looks like real detector noise.

    python -m src.metrica --data data/raw/metrica --keypoints calibration/clip_keypoints.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import coverage, speed_errors
from src.homography import LENGTH, WIDTH, dlt, load_keypoints, project
from src.metrics import MAX_SPEED, WINDOW_S, add_speeds, savgol_weights, window_frames
from src.uncertainty import (
    IMAGE_SIZE,
    ar1_noise,
    dlt_many,
    keypoint_jacobian,
    pixel_jacobian,
    project_many,
    speed_sigma,
    velocity_cov,
)

FPS = 25.0
CLIP = 250  # frames, 10 s
MOVING = 2.0  # m/s: below this the first-order speed band does not apply
WINDOWS = (0.2, 0.4, 0.6, 1.0, 1.6, 2.4)


@dataclass(frozen=True)
class Noise:
    """Pixel noise per axis. ``click_rho`` = 1: one calibration mistake per clip."""

    name: str
    foot_px: float
    foot_rho: float
    click_px: float
    click_rho: float


# Our clip: feet jitter by about 1.2 to 1.5 px around a smooth path, correlation 0.5 to 0.7
SCENARIOS = (
    Noise("independent foot noise", 1.5, 0.0, 2.0, 1.0),
    Noise("correlated foot noise", 1.5, 0.7, 2.0, 1.0),
    Noise("calibration noise only, fixed per clip", 0.0, 0.0, 2.0, 1.0),
    Noise("calibration noise only, new every frame", 0.0, 0.0, 2.0, 0.0),
)


def load_metrica(path: str | Path) -> np.ndarray:
    """One team's CSV as (frames, players, 2) in metres. The ball is left out.

    The file has three header rows. Columns are period, frame, time, then x, y per player and the
    ball, as fractions of a 105 x 68 m pitch with (0, 0) at the top left.
    """
    data = pd.read_csv(path, skiprows=3, header=None).to_numpy(dtype=float)
    players = data[:, 3:-2]
    return players.reshape(len(data), -1, 2) * [LENGTH, WIDTH]


def cut_clips(paths: np.ndarray, n: int, clip: int = CLIP) -> np.ndarray:
    """``n`` clips spread evenly over the match, shape (n, clip, players, 2)."""
    starts = np.linspace(0, len(paths) - clip, n).astype(int)
    return np.stack([paths[s : s + clip] for s in starts])


def film(
    clips: np.ndarray, pitch: np.ndarray, image: np.ndarray, noise: Noise, seed: int = 0
) -> pd.DataFrame:
    """Pitch table as ``src.homography`` writes it, but seen through a noisy camera."""
    rng = np.random.default_rng(seed)
    n, T, P, _ = clips.shape
    G = dlt(pitch, image)
    uv = project(G, clips.reshape(-1, 2)).reshape(clips.shape)
    with np.errstate(invalid="ignore"):
        ahead = clips @ G[2, :2] + G[2, 2] > 0
        inside = ((clips >= 0) & (clips <= [LENGTH, WIDTH])).all(axis=-1)
        seen = ahead & inside & ((uv >= 0) & (uv < IMAGE_SIZE)).all(axis=-1)
    foot = noise.foot_px * np.moveaxis(ar1_noise(rng, T, (n, P, 2), noise.foot_rho), 0, 1)
    click = ar1_noise(rng, T, (n, *image.shape), noise.click_rho)
    click = noise.click_px * np.moveaxis(click, 0, 1).reshape(n * T, *image.shape)
    H = np.linalg.inv(dlt_many(pitch, image + click))
    xy = project_many(H, (uv + foot).reshape(n * T, P, 2)).reshape(clips.shape)
    c, t, p = np.nonzero(seen)
    return pd.DataFrame(
        {
            "clip": c,
            "player": p,
            "frame": t,
            "track_id": c * P + p,
            "team": 0,
            "pitch_x": xy[c, t, p, 0],
            "pitch_y": xy[c, t, p, 1],
            "on_pitch": True,
        }
    )


def add_truth(speeds: pd.DataFrame, clips: np.ndarray, window_s: float) -> pd.DataFrame:
    """Add ``true_speed`` (central difference over 2 frames) and ``clean_speed``.

    ``clean_speed`` is our filter on the noise-free path. estimate - clean is noise,
    clean - true is what the smoothing does.
    """
    w = savgol_weights(window_frames(window_s, FPS), FPS)
    true = np.full(clips.shape[:3], np.nan)
    true[:, 1:-1] = np.linalg.norm(clips[:, 2:] - clips[:, :-2], axis=-1) * FPS / 2
    with np.errstate(invalid="ignore"):  # a few paths jump: a glitch in the data, not a run
        glitch = (np.linalg.norm(np.diff(clips, axis=1), axis=-1) * FPS > MAX_SPEED).any(axis=1)
    true[np.broadcast_to(glitch[:, None], true.shape)] = np.nan
    df = speeds[speeds["speed"].notna()].copy()
    c, t, p = (df[k].to_numpy() for k in ("clip", "frame", "player"))
    path = clips[c[:, None], t[:, None] + np.arange(len(w)) - len(w) // 2, p[:, None]]
    v = np.einsum("t,mtd->md", w, path)
    x, y = clips[c, t, p].T
    return df.assign(
        true_x=x,
        true_y=y,
        clean_vx=v[:, 0],
        clean_vy=v[:, 1],
        clean_speed=np.hypot(*v.T),
        true_speed=true[c, t, p],
    )


def bands(
    df: pd.DataFrame,
    clips: np.ndarray,
    pitch: np.ndarray,
    image: np.ndarray,
    noise: Noise,
    chunk: int = 5000,
) -> pd.DataFrame:
    """Add ``sigma_naive`` (every frame independent) and ``sigma_full`` (the real correlation).

    Both are given the true noise size, so a difference in coverage comes from the correlation.
    """
    w = savgol_weights(window_frames(WINDOW_S, FPS), FPS)
    G = dlt(pitch, image)
    H = np.linalg.inv(G)
    out = {"sigma_naive": [], "sigma_full": []}
    for k in range(0, len(df), chunk):
        part = df.iloc[k : k + chunk]
        c, t, p = (part[name].to_numpy()[:, None] for name in ("clip", "frame", "player"))
        uv = project(G, clips[c, t + np.arange(len(w)) - len(w) // 2, p].reshape(-1, 2))
        foot = pixel_jacobian(H, uv).reshape(len(part), len(w), 2, 2)
        click = keypoint_jacobian(pitch, image, uv).reshape(len(part), len(w), 2, -1)
        v = part[["vx", "vy"]].to_numpy()  # what a real system has: its own estimate
        for name, rho_f, rho_c in (
            ("sigma_naive", 0.0, 0.0),
            ("sigma_full", noise.foot_rho, noise.click_rho),
        ):
            cov = velocity_cov(foot, w, noise.foot_px, rho_f)
            cov = cov + velocity_cov(click, w, noise.click_px, rho_c)
            out[name].append(speed_sigma(cov, v))
    return df.assign(**{name: np.concatenate(s) for name, s in out.items()})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Speed error on Metrica paths with known noise.")
    p.add_argument("--data", required=True, help="folder with the Metrica Sample_Game CSVs")
    p.add_argument("--keypoints", required=True, help="CSV with frame,name,u,v: virtual camera")
    p.add_argument("--clips", type=int, default=40, help="10 s clips per team file")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)

    files = sorted(Path(args.data).glob("Sample_Game_[12]_RawTrackingData_*_Team.csv"))
    if not files:
        p.error(f"no Sample_Game_1 or _2 tracking CSVs in {args.data}")
    pitch, image, _, _ = load_keypoints(args.keypoints)
    teams = [cut_clips(load_metrica(f), args.clips) for f in files]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, windows, kept = [], [], []
    for noise in SCENARIOS:
        parts = []
        for k, clips in enumerate(teams):
            table = film(clips, pitch, image, noise, seed=k)
            df = add_truth(add_speeds(table, FPS), clips, WINDOW_S)
            df = df[df["frame"] % 5 == 0]  # neighbours share most of their window
            parts.append(bands(df, clips, pitch, image, noise).assign(file=k))
            if noise.name == "correlated foot noise":
                for s in WINDOWS:
                    d = add_truth(add_speeds(table, FPS, window_s=s), clips, s)
                    windows.append(
                        d.assign(window_s=s)[
                            ["window_s", "frame", "speed", "clean_speed", "true_speed"]
                        ]
                    )
        df = pd.concat(parts, ignore_index=True)
        moving = df[df["clean_speed"] > MOVING]
        error = moving["speed"] - moving["clean_speed"]
        row = {"scenario": noise.name, **speed_errors(moving["speed"], moving["clean_speed"])}
        for name in ("naive", "full"):
            for z in (1, 2):
                row[f"cover_{name}_{z}s"] = coverage(error, moving[f"sigma_{name}"], z)
        slow = df[df["clean_speed"] < 0.5]
        row["cover_full_1s_standing"] = coverage(
            slow["speed"] - slow["clean_speed"], slow["sigma_full"], 1
        )
        row["bias_standing"] = speed_errors(slow["speed"], slow["clean_speed"])["bias"]
        rows.append(row)
        kept.append(df.assign(scenario=noise.name))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "metrica_summary.csv", index=False)
    columns = [
        "scenario",
        "file",
        "clip",
        "player",
        "frame",
        "true_x",
        "true_y",
        "speed",
        "clean_speed",
        "true_speed",
        "sigma_naive",
        "sigma_full",
    ]
    pd.concat(kept)[columns].round(4).to_csv(out_dir / "metrica_errors.csv", index=False)

    w = pd.concat(windows)
    # the longest window blanks most, so compare every window on frames that all of them can fill
    edge = window_frames(max(WINDOWS), FPS) // 2
    w = w[w["frame"].between(edge, CLIP - 1 - edge) & (w["true_speed"] > MOVING)]
    table = []
    for s, g in w.groupby("window_s"):
        table.append(
            {
                "window_s": s,
                **speed_errors(g["speed"], g["true_speed"]),
                "noise_rmse": speed_errors(g["speed"], g["clean_speed"])["rmse"],
                "smoothing_rmse": speed_errors(g["clean_speed"], g["true_speed"])["rmse"],
            }
        )
    window_table = pd.DataFrame(table)
    window_table.to_csv(out_dir / "metrica_windows.csv", index=False)
    print("speeds in km/h, moving players only\n", summary.round(3).T.to_string())
    print(window_table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
