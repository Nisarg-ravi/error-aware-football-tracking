"""Day 8: build the static results page in ``public/`` from the saved results.

    python -m app.build_page

Nothing is computed again: the CSVs in ``app/results`` are the outputs of Days 6 and 7. The page
needs no server, so Vercel only has to serve the ``public`` folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from app import figures
from src.metrics import KMH
from src.render import label

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PUBLIC = HERE.parent / "public"

# Numbers that need the full evaluation data (confidence intervals and the share found).
# tests/test_page.py checks that the README says the same.
README_NUMBERS = {
    "mae": "2.1 km/h mean error",
    "mae_ci": "95% interval 1.9 to 2.3, RMSE 3.0",
    "found": "For **58%** of the reference speeds",
    "coverage": "**Yes, 68%** (65 to 71)",
    "coverage2": "**No, 90%**",
}


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


def clip_data(bands: pd.DataFrame) -> dict:
    """Per player: frame, position, label, speed, sigma and whether the number may be trusted."""
    players = {}
    for track_id, d in bands.groupby("track_id"):
        d = d.sort_values("frame")
        players[int(track_id)] = {
            "team": int(d["team"].mode().iloc[0]),
            "frame": d["frame"].tolist(),
            "x": d["pitch_x"].round(2).tolist(),
            "y": d["pitch_y"].round(2).tolist(),
            "label": [
                label(v, s).replace("+", "±") for v, s in zip(d["speed"], d["sigma"], strict=True)
            ],
            "v": [None if pd.isna(v) else round(v * KMH, 1) for v in d["speed"]],
            "s": [None if pd.isna(s) else round(s * KMH, 1) for s in d["sigma"]],
            "ok": d["reliable"].astype(int).tolist(),
        }
    return {"fps": 25, "frames": int(bands["frame"].max()) + 1, "players": players}


def html_table(df: pd.DataFrame, columns: dict[str, str], digits: int = 2) -> str:
    """The numbers of a chart as a table that opens on click."""
    d = df[list(columns)].rename(columns=columns)
    body = d.to_html(
        index=False, border=0, na_rep="", float_format=lambda v: f"{v:.{digits}f}", justify="left"
    )
    return f'<details><summary>Show the numbers</summary><div class="scroll">{body}</div></details>'


def tables() -> dict[str, str]:
    errors = load("soccernet_errors")
    errors = errors[errors["comparison"].isin([figures.PIPELINE, figures.LABELLED])]
    study = load("calibration_noise_map")
    noise = pd.DataFrame(
        [
            (name, study[f"speed_mc_{rho}"].median(), study[f"speed_delta_{rho}"].median())
            for rho, name in figures.RHO.items()
        ],
        columns=["noise", "mc", "formula"],
    )
    cover = load("band_coverage")
    share = [c for c in cover if "_in_" in c]
    cover[share] = 100 * cover[share]
    return {
        "errors": html_table(errors, {
            "comparison": "Compared", "split": "Split by", "value": "Group", "clips": "Clips",
            "n": "Speeds", "mae": "MAE, km/h", "mae_matched": "MAE with equal smoothing"}),
        "noise": html_table(noise, {
            "noise": "Noise, 2 px", "mc": "Monte Carlo, km/h", "formula": "Formula, km/h"}),
        "windows": html_table(load("metrica_windows"), {
            "window_s": "Window, s", "rmse": "RMSE", "noise_rmse": "From noise",
            "smoothing_rmse": "From flattening"}),
        "keypoints": html_table(load("keypoint_ablation"), {
            "clicks": "Points used", "position_m": "Position, m", "speed_kmh": "Speed, km/h"}),
        "coverage": html_table(cover, {
            "split": "Split by", "value": "Group", "n": "Speeds", "sigma_in_1": "Fitted, ±1σ %",
            "sigma_in_2": "Fitted, ±2σ %", "sigma_pixel_in_1": "Pixel only, ±1σ %",
            "sigma_constant_in_1": "Same width, ±1σ %"}, digits=0),
    }  # fmt: skip


def all_figures() -> dict:
    study = load("calibration_noise_map")
    return {
        "clip-pitch": figures.clip_pitch(),
        "clip-player": figures.clip_player(),
        "error-map": figures.error_map(load("soccernet_map")),
        "conditions": figures.conditions(load("soccernet_errors")),
        "noise-map": figures.noise_map(study),
        "noise-lines": figures.noise_lines(study),
        "windows": figures.windows(load("metrica_windows")),
        "keypoints": figures.keypoints(load("keypoint_ablation")),
        "calibration": figures.calibration(load("band_calibration")),
        "coverage": figures.coverage(load("band_coverage")),
    }


def build(out: Path = PUBLIC) -> None:
    """Write ``index.html`` and ``data.js``. The other files in ``public`` are kept as they are."""
    study = load("calibration_noise_map")
    noise = {rho: study[f"speed_delta_{rho}"].round(4).tolist() for rho in figures.RHO}
    data = {
        "figures": {k: json.loads(f.to_json()) for k, f in all_figures().items()},
        "clip": clip_data(load("clip_bands")),
        "noise": {"sigma_px": figures.MAP_SIGMA_PX, "speed": noise},
    }
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for name, table in tables().items():
        html = html.replace(f"{{{{table:{name}}}}}", table)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (out / "data.js").write_text(f"window.PAGE = {text};\n", encoding="utf-8", newline="\n")
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=PUBLIC)
    out = p.parse_args(argv).out
    build(out)
    print(f"wrote {out / 'index.html'} and {out / 'data.js'}")


if __name__ == "__main__":
    main()
