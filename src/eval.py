"""Day 6: how wrong are the speeds, and where on the pitch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.homography import WIDTH
from src.metrics import KMH


def speed_errors(estimate: np.ndarray, reference: np.ndarray) -> dict:
    """Error summary in km/h for speeds given in m/s. Pairs with a blank are left out."""
    e = (np.asarray(estimate, dtype=float) - np.asarray(reference, dtype=float)) * KMH
    e = e[np.isfinite(e)]
    if not len(e):
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "p95": np.nan}
    return {
        "n": len(e),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e**2).mean())),
        "bias": float(e.mean()),
        "p95": float(np.quantile(np.abs(e), 0.95)),
    }


def coverage(error: np.ndarray, sigma: np.ndarray, z: float = 1.0) -> float:
    """Share of errors inside +- z sigma. For Gaussian errors: 68.3% at z = 1, 95.4% at z = 2."""
    error, sigma = np.asarray(error, dtype=float), np.asarray(sigma, dtype=float)
    ok = np.isfinite(error) & np.isfinite(sigma)
    return float((np.abs(error[ok]) <= z * sigma[ok]).mean()) if ok.any() else np.nan


def depth_band(pitch_y: np.ndarray) -> pd.Categorical:
    """Third of the pitch by distance from the camera. y = 0 is the far touchline."""
    edges = [-np.inf, WIDTH / 3, 2 * WIDTH / 3, np.inf]
    return pd.cut(np.asarray(pitch_y, dtype=float), edges, labels=["far", "middle", "near"])


# ---------------------------------------------------------------------------
# SoccerNet summary
# ---------------------------------------------------------------------------

MOVING = 2.0  # m/s, on the reference speed
COLUMNS = [
    "clip", "comparison", "frame", "ref_id", "speed", "speed_matched", "ref_speed", "ref_x",
    "ref_y", "depth", "position_error", "m_per_px", "outside_px", "line_rms_px", "mixed",
    "ref_rows",
]  # fmt: skip


def clip_interval(
    df: pd.DataFrame, column: str = "speed", trials: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the MAE in km/h, resampling whole clips.

    Frames of one clip share a camera, a calibration and players, so they are not independent.
    Resampling frames instead would give an interval that is far too narrow.
    """
    e = (df[column] - df["ref_speed"]).abs() * KMH
    per_clip = e.groupby(df["clip"]).agg(["sum", "count"]).to_numpy(dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(per_clip), (trials, len(per_clip)))
    total = per_clip[pick].sum(axis=1)
    return tuple(np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975]))


def break_down(df: pd.DataFrame) -> pd.DataFrame:
    """Speed error per comparison, overall and split by each possible cause."""
    zoom = pd.cut(
        df["m_per_px"],
        [0, 0.025, 0.035, 0.05, np.inf],
        labels=["close-up (< 2.5 cm/px)", "2.5-3.5 cm/px", "3.5-5 cm/px", "wide (> 5 cm/px)"],
    )
    outside = pd.cut(
        df["outside_px"],
        [-1, 0, 50, 150, np.inf],
        labels=["inside the lines", "up to 50 px outside", "50-150 px", "over 150 px"],
    )
    fit = pd.cut(
        df["line_rms_px"],
        [0, 2, 3, 5, np.inf],
        labels=["under 2 px", "2-3 px", "3-5 px", "over 5 px"],
    )
    clean = np.where(df["mixed"], "ID switch or lost in window", "same person all the way")
    splits = {
        "all": pd.Series("moving", index=df.index),
        "distance from camera": df["depth"],
        "zoom": zoom,
        "outside the visible lines": outside,
        "line fit error": fit,
        "tracker": pd.Series(clean, index=df.index),
    }
    rows = []
    for name, g in df.groupby("comparison"):
        for split, labels in splits.items():
            if split == "tracker" and name != "full pipeline":
                continue  # the other two use the labelled boxes and identities
            for value, part in g.groupby(labels.loc[g.index], observed=True):
                e = speed_errors(part["speed"], part["ref_speed"])
                matched = speed_errors(part["speed_matched"], part["ref_speed"])
                rows.append(
                    {
                        "comparison": name,
                        "split": split,
                        "value": value,
                        "clips": part["clip"].nunique(),
                        "shown": part["speed"].notna().mean(),
                        **e,
                        "mae_matched": matched["mae"],
                        "rmse_matched": matched["rmse"],
                        "position_m": part["position_error"].median(),
                    }
                )
    return pd.DataFrame(rows)


def error_map(df: pd.DataFrame, step: float = 7.5, min_rows: int = 200) -> pd.DataFrame:
    """MAE in km/h in squares of the pitch. Squares with little data are left out."""
    df = df[df["speed"].notna()]
    x, y = ((df[c] // step + 0.5) * step for c in ("ref_x", "ref_y"))
    e = (df["speed"] - df["ref_speed"]).abs() * KMH
    table = e.groupby([df["comparison"], x.rename("x"), y.rename("y")]).agg(["mean", "count"])
    table["clips"] = df.groupby([df["comparison"], x.rename("x"), y.rename("y")])["clip"].nunique()
    table = table[(table["count"] >= min_rows) & (table["clips"] >= 3)]
    return table.rename(columns={"mean": "mae", "count": "n"}).reset_index()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Summarise the files written by src.soccernet.")
    p.add_argument("--pairs", nargs="+", required=True, help="SNGS-xxx_pairs.csv.gz files")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)
    df = pd.concat([pd.read_csv(f, usecols=COLUMNS) for f in args.pairs], ignore_index=True)
    df = df[df["ref_speed"] > MOVING]

    out_dir = Path(args.out_dir)
    table = break_down(df)
    table.to_csv(out_dir / "soccernet_errors.csv", index=False)
    error_map(df).to_csv(out_dir / "soccernet_map.csv", index=False)
    print(table.round(2).to_string(index=False))
    per_clip = []
    for (name, clip), g in df.groupby(["comparison", "clip"]):
        per_clip.append(
            {
                "comparison": name,
                "clip": clip,
                "shown": g["speed"].notna().mean(),
                "found": g["speed"].notna().sum() / g["ref_rows"].iloc[0],
                "line_rms_px": g["line_rms_px"].median(),
                "position_m": g["position_error"].median(),
                **speed_errors(g["speed"], g["ref_speed"]),
                "mae_matched": speed_errors(g["speed_matched"], g["ref_speed"])["mae"],
            }
        )
    pd.DataFrame(per_clip).to_csv(out_dir / "soccernet_clips.csv", index=False)
    for name, g in df.groupby("comparison"):
        first = g.groupby("clip")["ref_rows"].first()
        print(f"{name}: {g['speed'].notna().sum() / first.sum():.0%} of the reference speeds found")
        for column in ("speed", "speed_matched"):
            low, high = clip_interval(g, column)
            print(
                f"{name}, {column}: 95% interval of the MAE over {g['clip'].nunique()} clips "
                f"{low:.2f} to {high:.2f} km/h"
            )


if __name__ == "__main__":
    main()
