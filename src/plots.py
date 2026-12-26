"""Day 6 figures, drawn from the CSVs that the other modules write.

python -m src.plots --out-dir data/out --assets assets
"""

from __future__ import annotations

import argparse
from math import erf
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.homography import LENGTH, WIDTH, pitch_line_points

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#73726c"


def draw_pitch(ax: plt.Axes) -> None:
    pts, _, line_id = pitch_line_points()
    for k in np.unique(line_id):
        ax.plot(*pts[line_id == k].T, color="black", lw=0.7, alpha=0.6)
    ax.set(xlim=(-2, LENGTH + 2), ylim=(WIDTH + 2, -2), aspect="equal", xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)


def noise_map(study: pd.DataFrame, path: Path) -> None:
    panels = [
        ("pos_mc", "Position error (m)"),
        ("speed_mc_0", "Speed error, new calibration noise\nin every frame (km/h)"),
        ("speed_mc_1", "Speed error, one calibration mistake\nfor the whole clip (km/h)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    speed_max = study["speed_mc_0"].quantile(0.98)
    for ax, (column, title) in zip(axes, panels, strict=True):
        top = study[column].quantile(0.98) if column == "pos_mc" else speed_max
        grid = study.pivot(index="y", columns="x", values=column)
        mesh = ax.pcolormesh(grid.columns, grid.index, grid, cmap="Blues", vmin=0, vmax=top)
        draw_pitch(ax)
        ax.set_title(title, fontsize=11)
        fig.colorbar(mesh, ax=ax, shrink=0.75, extend="max")
    fig.supxlabel("Top of each pitch = far from the camera. White = outside the picture.", size=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def metrica_figure(errors: pd.DataFrame, windows: pd.DataFrame, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    df = errors[(errors["scenario"] == "correlated foot noise") & (errors["clean_speed"] > 2)]
    error = (df["speed"] - df["clean_speed"]).abs()
    z = np.linspace(0, 3, 61)
    normal = [erf(k / np.sqrt(2)) for k in z]
    a.plot(z, normal, color="black", lw=1.2, ls="--", label="ideal (Gaussian)")
    for column, colour, label in (
        ("sigma_full", BLUE, "band that knows the correlation"),
        ("sigma_naive", ORANGE, "textbook band (independent frames)"),
    ):
        ratio = (error / df[column]).to_numpy()
        a.plot(z, [(ratio <= k).mean() for k in z], color=colour, lw=2, label=label)
    a.axvline(1, color=GREY, lw=0.7)
    a.set(
        xlabel="band half-width (number of sigmas)",
        ylabel="share of errors inside the band",
        xlim=(0, 3),
        ylim=(0, 1.02),
        title="Does the band hold what it promises?",
    )
    a.legend(frameon=False, loc="lower right")
    for column, colour, label in (
        ("rmse", "black", "total"),
        ("noise_rmse", ORANGE, "from noise"),
        ("smoothing_rmse", BLUE, "from smoothing too much"),
    ):
        b.plot(windows["window_s"], windows[column], "o-", color=colour, lw=2, label=label)
    b.set(
        xlabel="smoothing window (s)",
        ylabel="speed RMSE (km/h)",
        ylim=(0, None),
        title="Choosing the smoothing window",
    )
    b.legend(frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def soccernet_figure(errors: pd.DataFrame, squares: pd.DataFrame, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained", width_ratios=[3, 2])
    grid = squares[squares["comparison"] == "labelled lines"].pivot(
        index="y", columns="x", values="mae"
    )
    mesh = a.pcolormesh(grid.columns, grid.index, grid, cmap="Blues", vmin=0)
    draw_pitch(a)
    clips = errors[(errors["comparison"] == "labelled lines") & (errors["split"] == "all")]
    a.set_title(
        f"Speed MAE by place on the pitch, {clips['clips'].iloc[0]} clips\n"
        "(calibrated on the labelled lines)",
        fontsize=11,
    )
    fig.colorbar(mesh, ax=a, shrink=0.8, label="km/h")
    part = errors[errors["split"] == "outside the visible lines"]
    for name, colour in (("labelled lines", BLUE), ("full pipeline", ORANGE)):
        g = part[part["comparison"] == name]
        if len(g):
            b.plot(g["value"], g["mae"], "o-", color=colour, lw=2, label=f"{name}, as reported")
            b.plot(
                g["value"],
                g["mae_matched"],
                "o--",
                color=colour,
                lw=1.5,
                label=f"{name}, equal smoothing",
            )
    b.set(
        ylim=(0, None),
        ylabel="speed MAE (km/h)",
        xlabel="player position in the picture",
        title="Error grows outside the visible pitch lines",
    )
    b.legend(frameon=False, fontsize=9)
    b.spines[["top", "right"]].set_visible(False)
    b.grid(alpha=0.25)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def band_figure(curve: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """Predicted sigma against observed error, and coverage per clip."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    names = {
        "sigma": (BLUE, "o-", "fitted band, on unseen clips"),
        "sigma_pixel": (ORANGE, "s-", "pixel noise only (1.5 px)"),
    }
    for band, (colour, style, text) in names.items():
        g = curve[curve["band"] == band]
        a.plot(g["predicted"], g["observed"], style, color=colour, lw=2, label=text)
    top = curve[["predicted", "observed"]].to_numpy().max() * 1.08
    a.plot([0, top], [0, top], "--", color="black", lw=1.2, label="ideal")
    a.set(
        xlim=(0, top),
        ylim=(0, top),
        aspect="equal",
        xlabel="predicted sigma (km/h)",
        ylabel="observed error, 68% quantile (km/h)",
        title="Does a wider band mean a larger error?",
    )
    a.legend(frameon=False, loc="lower right", fontsize=9)
    clips = table[table["split"] == "clip"].sort_values("sigma_in_1")
    y = np.arange(len(clips))
    for column, (colour, style, text) in zip(
        ("sigma_in_1", "sigma_pixel_in_1"), names.values(), strict=True
    ):
        b.plot(clips[column] * 100, y, style[0], color=colour, ms=7, label=text)
    b.axvline(68.3, color="black", ls="--", lw=1.2)
    b.text(68.3, len(clips) - 0.4, "ideal 68%", ha="center", va="bottom", fontsize=9)
    b.set(
        yticks=y,
        yticklabels=clips["value"],
        xlim=(0, 100),
        ylim=(-0.6, len(clips) + 0.2),
        xlabel="errors inside +-1 sigma (%)",
        title="Coverage in each SoccerNet clip",
    )
    b.legend(frameon=False, loc="lower left", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Draw the Day 6 figures.")
    p.add_argument("--out-dir", default="data/out", help="folder with the CSVs")
    p.add_argument("--assets", default="assets")
    args = p.parse_args(argv)
    out, assets = Path(args.out_dir), Path(args.assets)
    if (out / "calibration_noise_map.csv").exists():
        noise_map(pd.read_csv(out / "calibration_noise_map.csv"), assets / "day6_noise_map.png")
    if (out / "metrica_errors.csv").exists():
        metrica_figure(
            pd.read_csv(out / "metrica_errors.csv"),
            pd.read_csv(out / "metrica_windows.csv"),
            assets / "day6_metrica.png",
        )
    if (out / "band_coverage.csv").exists():
        band_figure(
            pd.read_csv(out / "band_calibration.csv"),
            pd.read_csv(out / "band_coverage.csv"),
            assets / "day6_bands.png",
        )
    if (out / "soccernet_map.csv").exists():
        squares = pd.read_csv(out / "soccernet_map.csv")
        if len(squares):  # empty with fewer than 3 clips
            errors = pd.read_csv(out / "soccernet_errors.csv")
            soccernet_figure(errors, squares, assets / "day6_soccernet.png")


if __name__ == "__main__":
    main()
