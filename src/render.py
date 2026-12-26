"""Day 6: the video with a +- band on every speed, next to a top-down pitch.

    python -m src.render --source data/raw/clip.mp4 --speeds data/out/clip_speeds.csv \
        --homography data/out/clip_homography.csv

A number is grey when its band is wider than ``--max-sigma`` or the pitch lines do not fit, and "--"
when nothing was measured.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.bands import BAND_FILE, MAX_SIGMA, band_sigma, band_terms, is_reliable, load_band
from src.homography import LENGTH, WIDTH, pitch_line_points
from src.metrics import KMH, video_fps

LEFT, RIGHT = (1280, 720), (640, 720)
SCALE, PAD, TOP = 5.7, 20, 60  # map: px per metre, border and top margin
TEAMS = {0: (255, 190, 90), 1: (255, 255, 255), -1: (0, 220, 255)}  # BGR
GREY = (165, 165, 165)
OUTLINE = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def add_bands(
    speeds: pd.DataFrame, calib: pd.DataFrame, k: np.ndarray, fps: float,
    max_sigma: float = MAX_SIGMA,
) -> pd.DataFrame:  # fmt: skip
    """Add ``sigma`` (m/s) and ``reliable``. No band means not reliable."""
    sigma = band_sigma(band_terms(speeds, calib, fps), k)
    line_error = speeds["frame"].map(calib.set_index("frame")["rms_px"])
    return speeds.assign(sigma=sigma, reliable=is_reliable(sigma, line_error, max_sigma))


def label(speed: float, sigma: float) -> str:
    """ "19+2" for 19 +- 2 km/h (``put`` turns the + into a +-), "--" for no measurement.

    The band is rounded up, so that rounding never makes a number look better than it is.
    """
    if not (np.isfinite(speed) and np.isfinite(sigma)):
        return "--"
    return f"{speed * KMH:.0f}+{np.ceil(sigma * KMH - 1e-9):.0f}"


def put(img: np.ndarray, text: str, org: tuple, colour: tuple, size: float = 0.5) -> None:
    """Text with a dark outline. OpenCV's old fonts have no +- sign, so each + is drawn by hand."""
    arm = max(round(9 * size), 2)
    for k, part in enumerate(text.split("+")):
        x, y = org
        if k:
            c = (x + arm + 2, y - round(11 * size))
            strokes = [
                ((c[0] - arm, c[1]), (c[0] + arm, c[1])),
                ((c[0], c[1] - arm), (c[0], c[1] + arm)),
                ((c[0] - arm, y), (c[0] + arm, y)),
            ]
            for ink, thick in ((OUTLINE, 3), (colour, 1)):
                for a, b in strokes:
                    cv2.line(img, a, b, ink, thick, cv2.LINE_AA)
            x += 2 * arm + 5
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            cv2.putText(img, part, (x + dx, y + dy), FONT, size, OUTLINE, 1, cv2.LINE_AA)
        cv2.putText(img, part, (x, y), FONT, size, colour, 1, cv2.LINE_AA)
        org = (x + cv2.getTextSize(part, FONT, size, 1)[0][0], y)


def to_map(x: float, y: float) -> tuple[int, int]:
    return round(PAD + x * SCALE), round(TOP + y * SCALE)


def empty_map(max_sigma: float) -> np.ndarray:
    """Right-hand side without players: pitch, title and legend. Drawn once."""
    img = np.full((RIGHT[1], RIGHT[0], 3), (32, 32, 32), np.uint8)
    cv2.rectangle(img, to_map(-2, -2), to_map(LENGTH + 2, WIDTH + 2), (50, 110, 50), -1)
    for x, y in pitch_line_points(0.25)[0]:
        cv2.circle(img, to_map(x, y), 1, (215, 215, 215), -1)
    put(img, "Seen from above", (PAD, 32), (255, 255, 255), 0.65)
    y = to_map(0, WIDTH)[1] + 45
    put(img, "19+2  speed in km/h, right about 2 times in 3", (PAD, y), (255, 255, 255))
    text = f"19+5  grey: band wider than {max_sigma * KMH:.0f} km/h, or bad line fit"
    put(img, text, (PAD, y + 26), GREY)
    put(img, "--  not measured", (PAD, y + 52), GREY)
    return img


def draw_map(base: np.ndarray, now: pd.DataFrame, trail: pd.DataFrame) -> np.ndarray:
    """Players from above, the last second of their paths, and the three fastest reliable ones."""
    img = base.copy()
    for r in trail.itertuples():
        colour = TEAMS[r.team] if r.reliable else GREY
        cv2.circle(img, to_map(r.pitch_x, r.pitch_y), 1, colour, -1)
    for r in now.itertuples():
        q = to_map(r.pitch_x, r.pitch_y)
        cv2.circle(img, q, 7, (0, 0, 0), -1)
        cv2.circle(img, q, 6, TEAMS[r.team] if r.reliable else GREY, -1)
        put(img, str(r.track_id), (q[0] + 8, q[1] - 5), (255, 255, 255), 0.4)
    y = to_map(0, WIDTH)[1] + 135
    put(img, "Fastest reliable speeds now", (PAD, y), (255, 255, 255), 0.55)
    best = now[now["reliable"]].nlargest(3, "speed")
    for i, r in enumerate(best.itertuples()):
        text = f"ID {r.track_id}:  {label(r.speed, r.sigma)} km/h"
        put(img, text, (PAD, y + 28 * (i + 1)), TEAMS[r.team], 0.55)
    return img


def draw_match(frame: np.ndarray, now: pd.DataFrame) -> np.ndarray:
    """The picture with a box, ID and speed band on each player."""
    sx, sy = LEFT[0] / frame.shape[1], LEFT[1] / frame.shape[0]
    img = cv2.resize(frame, LEFT, interpolation=cv2.INTER_AREA)
    for r in now.itertuples():
        colour = TEAMS[r.team] if r.reliable else GREY
        a, b = (round(r.x1 * sx), round(r.y1 * sy)), (round(r.x2 * sx), round(r.y2 * sy))
        cv2.rectangle(img, a, b, colour, 1)
        put(img, f"{r.track_id}: {label(r.speed, r.sigma)}", (a[0] - 8, a[1] - 5), colour, 0.45)
    return img


def render(
    source: str | Path, bands: pd.DataFrame, video_out: str | Path, max_sigma: float = MAX_SIGMA
) -> int:
    """Write the side-by-side mp4 (1920 x 720). Returns the number of frames."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (LEFT[0] + RIGHT[0], LEFT[1])
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    base, n = empty_map(max_sigma), 0
    by_frame = dict(tuple(bands.groupby("frame")))
    none = bands.iloc[:0]
    while n <= int(bands["frame"].max()):
        ok, frame = cap.read()
        if not ok:
            break
        now = by_frame.get(n, none)
        trail = pd.concat([by_frame.get(f, none) for f in range(max(n - round(fps), 0), n + 1)])
        writer.write(np.hstack([draw_match(frame, now), draw_map(base, now, trail)]))
        n += 1
    cap.release()
    writer.release()
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Video with speed bands and a top-down pitch.")
    p.add_argument("--source", required=True)
    p.add_argument("--speeds", required=True, help="CSV written by src.metrics")
    p.add_argument("--homography", required=True, help="CSV written by src.homography")
    p.add_argument("--band", default=str(BAND_FILE), help="written by src.bands")
    p.add_argument("--max-sigma", type=float, default=MAX_SIGMA * KMH, help="grey above, in km/h")
    p.add_argument("--no-video", action="store_true", help="only write the CSV")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)

    max_sigma = args.max_sigma / KMH
    fps = video_fps(args.source)
    speeds, calib = pd.read_csv(args.speeds), pd.read_csv(args.homography)
    bands = add_bands(speeds, calib, load_band(args.band), fps, max_sigma)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.speeds).stem.removesuffix("_speeds")
    bands.to_csv(out_dir / f"{stem}_bands.csv", index=False)
    shown = bands[bands["speed"].notna()]
    print(f"{len(shown)} speeds, median band +-{shown['sigma'].median() * KMH:.1f} km/h, ", end="")
    print(f"grey: {1 - shown['reliable'].mean():.1%}")
    if not args.no_video:
        video_out = out_dir / f"{stem}_bands.mp4"
        print(f"wrote {render(args.source, bands, video_out, max_sigma)} frames to {video_out}")


if __name__ == "__main__":
    main()
