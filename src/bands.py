"""Day 6: a +- band for every speed, and a check that the band tells the truth.

``src.uncertainty`` propagates pixel noise with a size we choose. Real errors have more sources, so
the band here adds five independent parts, all in m/s, as squares:

    sigma^2 = (k0 floor)^2 + (k1 pixel)^2 + (k2 slide)^2 + (k3 outside)^2 + (k4 speed)^2

* floor:   1 m/s, an error that is always there
* pixel:   speed error from 1 px of foot noise (delta method, correlated frames)
* slide:   fake speed if the change of box height in the window is all at the feet
* outside: distance outside the visible pitch lines, in units of 100 px (extrapolated homography)
* speed:   the speed itself (smoothing cuts corners and sudden changes of speed)

The five k are fitted on SoccerNet so that 68.3% of the errors fall inside. Coverage is only ever
measured on clips that the fit has not seen.

    python -m src.bands --pairs data/out/soccernet_pairs_12clips.csv.gz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.eval import coverage
from src.homography import H_COLUMNS, dlt, pitch_line_points, project
from src.metrics import KMH, WINDOW_S, savgol_weights, window_frames
from src.uncertainty import IMAGE_SIZE, correlated_gain, pixel_jacobian

FPS = 25.0
FOOT_PX, FOOT_RHO = 1.5, 0.7  # measured on our own clip, before looking at SoccerNet
TERMS = ["floor", "pixel", "slide", "outside", "speed"]
ONE_SIGMA = 0.6827
MAX_SIGMA = 3.0 / KMH  # m/s. A wider band than this is drawn in grey
MAX_LINE_ERROR = 5.0  # px. Above this the calibration itself is suspect, so also grey
BAND_FILE = Path("calibration/speed_band.json")


# ---------------------------------------------------------------------------
# The parts of the band
# ---------------------------------------------------------------------------


def outside_hull_px(G: np.ndarray, uv: np.ndarray, size: tuple = IMAGE_SIZE) -> np.ndarray:
    """Pixels from each point to the area spanned by the pitch lines in the picture, 0 inside.

    G maps pitch to image. NaN when fewer than 3 line points are in the picture.
    """
    pts = pitch_line_points(1.0)[0]
    q = project(G, pts)
    ahead = np.c_[pts, np.ones(len(pts))] @ G[2]
    foot_side = np.sign(np.median(np.c_[project(np.linalg.inv(G), uv), np.ones(len(uv))] @ G[2]))
    seen = (ahead * foot_side > 0) & ((q >= 0) & (q < size)).all(axis=1)
    if seen.sum() < 3:
        return np.full(len(uv), np.nan)
    hull = cv2.convexHull(q[seen].astype(np.float32))
    signed = [cv2.pointPolygonTest(hull, (float(u), float(v)), True) for u, v in uv]
    return np.maximum(-np.array(signed), 0)


def band_terms(speeds: pd.DataFrame, calib: pd.DataFrame, fps: float = FPS) -> pd.DataFrame:
    """The columns ``TERMS`` for every row of a speed table. NaN where there is no speed.

    The Jacobian is taken at the middle of the window. It hardly changes within 0.6 s.
    """
    window = window_frames(WINDOW_S, fps)
    gain = correlated_gain(savgol_weights(window, fps), FOOT_RHO)
    df = speeds.reset_index(drop=True)
    foot = df[["foot_x", "foot_y"]].to_numpy(dtype=float)
    H_of = {int(r[0]): r[1:].reshape(3, 3) for r in calib[["frame", *H_COLUMNS]].to_numpy()}
    jac, outside = np.full((len(df), 2, 2), np.nan), np.full(len(df), np.nan)
    for frame, i in df.groupby("frame").indices.items():
        if frame in H_of:
            jac[i] = pixel_jacobian(H_of[frame], foot[i])
            outside[i] = outside_hull_px(np.linalg.inv(H_of[frame]), foot[i])
    v = df[["vx", "vy"]].to_numpy(dtype=float)
    speed = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        along = np.einsum("nki,nk->ni", jac, v / speed[:, None])  # m per px, along the movement
    height = (df["y2"] - df["y1"]).groupby(df["segment"])
    rolling = height.rolling(window, center=True, min_periods=1)
    change = (rolling.max() - rolling.min()).droplevel(0).reindex(df.index)
    seconds = (window - 1) / fps
    out = pd.DataFrame(
        {
            "floor": 1.0,
            "pixel": gain * np.linalg.norm(along, axis=1),
            "slide": change * np.abs(along[:, 1]) / seconds,
            "outside": outside / 100,
            "speed": speed,
        }
    )
    out.index = speeds.index
    return out.where(out.notna().all(axis=1))


def band_sigma(terms: pd.DataFrame, k: np.ndarray) -> np.ndarray:
    """Root of the summed squares, in m/s."""
    return np.sqrt((terms[TERMS].to_numpy() ** 2) @ (np.asarray(k) ** 2))


def is_reliable(
    sigma: np.ndarray, line_error_px: np.ndarray, max_sigma: float = MAX_SIGMA
) -> np.ndarray:
    """Narrow band and a calibration that fits the lines. Unknown (NaN) counts as not reliable."""
    return (np.asarray(sigma) <= max_sigma) & (np.asarray(line_error_px) <= MAX_LINE_ERROR)


# ---------------------------------------------------------------------------
# Fit and honest test
# ---------------------------------------------------------------------------


def fit_band(terms: pd.DataFrame, error: np.ndarray, level: float = ONE_SIGMA) -> np.ndarray:
    """The k >= 0 that make sigma the ``level`` quantile of |error| (quantile regression).

    Least squares would let a few huge errors set the width for everybody. The pinball loss only
    asks on which side of the band an error falls, so it aims at coverage directly.
    """
    X, e = terms[TERMS].to_numpy() ** 2, np.abs(np.asarray(error, dtype=float))
    ok = np.isfinite(X).all(axis=1) & np.isfinite(e)
    X, e = X[ok], e[ok]
    size = np.sqrt(np.maximum(X.mean(axis=0), 1e-12))
    start = np.quantile(e, level) / np.sqrt(len(TERMS)) / size

    def loss(log_k: np.ndarray) -> tuple[float, np.ndarray]:
        k2 = np.exp(2 * log_k)
        s = np.sqrt(X @ k2)
        over = e > s
        value = np.where(over, level * (e - s), (1 - level) * (s - e)).mean()
        slope = np.where(over, -level, 1 - level) / s
        return value, (slope[:, None] * X * k2).mean(axis=0)

    bounds = [(b - 7, b + 3) for b in np.log(start)]
    fit = minimize(loss, np.log(start), jac=True, method="L-BFGS-B", bounds=bounds)
    return np.exp(fit.x)


def held_out_sigma(df: pd.DataFrame, error: str = "error", every: int = 5) -> np.ndarray:
    """Sigma for each clip from a fit on all the other clips. Fits on every 5th frame for speed."""
    out = np.full(len(df), np.nan)
    clips, thin = df["clip"].to_numpy(), (df["frame"] % every == 0).to_numpy()
    for clip in np.unique(clips):
        train = df[(clips != clip) & thin]
        out[clips == clip] = band_sigma(df[clips == clip], fit_band(train, train[error]))
    return out


def coverage_interval(
    df: pd.DataFrame, sigma: str, error: str = "error", trials: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the 1-sigma coverage, resampling whole clips."""
    ok = df[[sigma, error]].notna().all(axis=1)
    inside = (df[error].abs() <= df[sigma])[ok].groupby(df["clip"][ok]).agg(["sum", "size"])
    pick = np.random.default_rng(seed).integers(0, len(inside), (trials, len(inside)))
    total = inside.to_numpy()[pick].sum(axis=1)
    low, high = np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975])
    return float(low), float(high)


# ---------------------------------------------------------------------------
# SoccerNet pairs
# ---------------------------------------------------------------------------


def homographies_from_rows(df: pd.DataFrame, min_rows: int = 5) -> pd.DataFrame:
    """Homography of each frame, got back from the foot points and their pitch positions.

    The pairs file has no homographies, but every row is an exact (pixel, pitch) pair, so the DLT
    returns the matrix that made them. Frames where it does not reproduce ``m_per_px`` are dropped.
    """
    rows = []
    for frame, g in df.groupby("frame"):
        if len(g) < min_rows:
            continue
        uv = g[["foot_x", "foot_y"]].to_numpy(dtype=float)
        try:
            H = dlt(uv, g[["pitch_x", "pitch_y"]].to_numpy(dtype=float))
            scale = np.sqrt(np.abs(np.linalg.det(pixel_jacobian(H, uv))))
            np.linalg.inv(H)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.allclose(scale, g["m_per_px"], rtol=0.02):
            rows.append([frame, *H.ravel()])
    return pd.DataFrame(rows, columns=["frame", *H_COLUMNS])


def load_pairs(path: str | Path) -> pd.DataFrame:
    """Rows of the full pipeline that show a speed, with the band terms and the errors in m/s."""
    pairs = pd.read_csv(path)
    parts = []
    for _, g in pairs[pairs["comparison"] == "full pipeline"].groupby("clip"):
        g = g.reset_index(drop=True)
        terms = band_terms(g, homographies_from_rows(g))
        parts.append(pd.concat([g.drop(columns="speed"), terms], axis=1))
    df = pd.concat(parts, ignore_index=True)
    shown = df["vx"].notna() & df["ref_speed"].notna()
    print(f"band terms for {df.loc[shown, 'pixel'].notna().mean():.1%} of the shown speeds")
    df = df[shown & df["pixel"].notna()].reset_index(drop=True)
    df["error"] = df["speed"] - df["ref_speed"]
    df["error_matched"] = df["speed_matched"] - df["ref_speed"]
    df["sigma_pixel"] = FOOT_PX * df["pixel"]
    df["sigma_constant"] = np.nan
    for clip in df["clip"].unique():
        test = df["clip"] == clip
        df.loc[test, "sigma_constant"] = df.loc[~test, "error"].abs().quantile(ONE_SIGMA)
    df["sigma"] = held_out_sigma(df)
    return df


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage of each band, overall and by the things that could break it."""
    kmh = pd.cut(df["speed"] * KMH, [0, 7, 15, 45], labels=["0-7", "7-15", "over 15"])
    grey = np.where(is_reliable(df["sigma"], df["line_rms_px"]), "shown", "grey")
    lost = np.where(df["line_rms_px"] > MAX_LINE_ERROR, "over 5 px", "under 5 px")
    lost_moving = pd.Series(lost, index=df.index).where(df["speed"] * KMH > 7)
    splits = {
        "all": np.full(len(df), "all"),
        "shown speed (km/h)": kmh,
        "drawn as": grey,
        "line fit, shown speed over 7 km/h": lost_moving,
        "clip": df["clip"],
    }
    rows = []
    for split, key in splits.items():
        for value, g in df.groupby(key, observed=True):
            row = {
                "split": split,
                "value": value,
                "n": len(g),
                "mae_kmh": g["error"].abs().mean() * KMH,
                "median_sigma_kmh": g["sigma"].median() * KMH,
            }
            for name in ("sigma_pixel", "sigma_constant", "sigma"):
                row[f"{name}_in_1"] = coverage(g["error"], g[name])
                row[f"{name}_in_2"] = coverage(g["error"], g[name], 2)
            rows.append(row)
    return pd.DataFrame(rows)


def calibration_curve(df: pd.DataFrame, sigma: str, bins: int = 10) -> pd.DataFrame:
    """Predicted sigma against the 68.3% quantile of |error|, in km/h, for equal-sized bins."""
    g = df.groupby(pd.qcut(df[sigma], bins, labels=False, duplicates="drop"))
    out = pd.DataFrame(
        {
            "predicted": g[sigma].median() * KMH,
            "observed": g["error"].apply(lambda e: e.abs().quantile(ONE_SIGMA)) * KMH,
            "rmse": g["error"].apply(lambda e: np.sqrt((e**2).mean())) * KMH,
            "n": g.size(),
        }
    )
    return out.reset_index(drop=True).assign(band=sigma)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fit the speed band and test it on unseen clips.")
    p.add_argument("--pairs", required=True, help="pairs from src.soccernet, with a clip column")
    p.add_argument("--out-dir", default="data/out")
    p.add_argument("--band", default=str(BAND_FILE), help="where to save the fitted band")
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_pairs(args.pairs)
    table = coverage_table(df)
    table.to_csv(out_dir / "band_coverage.csv", index=False)
    curve = [calibration_curve(df, s) for s in ("sigma", "sigma_pixel")]
    pd.concat(curve).to_csv(out_dir / "band_calibration.csv", index=False)
    print(table.round(2).to_string(index=False))
    for name in ("sigma_pixel", "sigma_constant", "sigma"):
        low, high = coverage_interval(df, name)
        print(f"{name}: 1-sigma coverage {coverage(df['error'], df[name]):.1%}, ", end="")
        print(f"95% interval over clips {low:.1%} to {high:.1%}")
    print(f"sigma, equal smoothing: {coverage(df['error_matched'], df['sigma']):.1%}")

    k = fit_band(df[df["frame"] % 5 == 0], df.loc[df["frame"] % 5 == 0, "error"])
    share = (df[TERMS] ** 2 * k**2).mean()
    print("share of sigma^2:", (share / share.sum()).round(3).to_dict())
    band = {"k": dict(zip(TERMS, k.round(4).tolist(), strict=True)), "clips": df["clip"].nunique()}
    Path(args.band).parent.mkdir(parents=True, exist_ok=True)
    Path(args.band).write_text(json.dumps(band, indent=2) + "\n")
    print("wrote", args.band, band["k"])


def load_band(path: str | Path = BAND_FILE) -> np.ndarray:
    k = json.loads(Path(path).read_text())["k"]
    return np.array([k[t] for t in TERMS])


if __name__ == "__main__":
    main()
