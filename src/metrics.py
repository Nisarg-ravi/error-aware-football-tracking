"""Day 5: speed, distance and sprints from pitch positions, with rules for when to show nothing.

Steps: cut each track wherever it stops being one player moving smoothly -> fit a short parabola
around every frame (Savitzky-Golay) and take its slope -> blank anything not physically possible.

    python -m src.metrics --pitch data/out/clip_pitch.csv --source data/raw/clip.mp4 --save-video

A speed is left blank (NaN) when

* the window around the frame crosses a gap, an ID switch or a jump, or runs off the track's end;
* the result is above 12 m/s (43 km/h), faster than any footballer.

A blank means "not measured". It is never filled in, and it never counts as zero.

What the rules miss: when another player slowly uncovers someone's legs, the bottom of the box
slides down over several frames. Each step is small and the speed is possible, so a fake burst
gets through.

The blank rules, the 0.6 s displacement baseline and the sprint definition follow the idea in
https://github.com/Sujar-Henry/pitch-replay (MIT). The code here is our own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs

from src.teams import OTHER

MAX_SPEED = 12.0  # m/s
MAX_STEP = 1.5  # metres between two neighbouring frames
SPRINT_SPEED, SPRINT_SECONDS = 7.0, 1.0
WINDOW_S = 0.6
KMH = 3.6
SPRINT_COLUMNS = ["track_id", "team", "start_frame", "end_frame", "seconds", "top_speed"]


# ---------------------------------------------------------------------------
# Velocity filters
# ---------------------------------------------------------------------------


def window_frames(seconds: float, fps: float) -> int:
    """Odd number of frames spanning about ``seconds``: 0.6 s at 25 fps is 7 + 1 + 7 = 15."""
    if not (seconds > 0 and fps > 0):
        raise ValueError("window and fps must be positive")
    return 2 * max(int(seconds * fps / 2 + 1e-9), 1) + 1


def savgol_weights(window: int, fps: float, order: int = 2) -> np.ndarray:
    """Weights w with ``velocity = sum(w * positions in the window)``.

    Savitzky-Golay fits a polynomial to the window by least squares and takes its slope at the
    middle. That slope is a fixed weighted sum of the positions, the same weights in every frame.
    """
    return savgol_coeffs(window, order, deriv=1, delta=1 / fps, use="dot")


def displacement_weights(window: int, fps: float) -> np.ndarray:
    """Baseline: (last position - first position) / time. Everything in between is ignored."""
    w = np.zeros(window)
    w[-1] = fps / (window - 1)
    w[0] = -w[-1]
    return w


def noise_gain(weights: np.ndarray) -> float:
    """How much a filter multiplies position noise: sigma_v = gain * sigma_p, in 1/s.

    Var(sum w_i e_i) = sigma^2 * sum w_i^2. This needs the noise to be *independent* from frame to
    frame. Noise that drifts slowly is not removed by the window and makes the real error larger.
    """
    return float(np.sqrt(np.sum(np.asarray(weights) ** 2)))


def filter_velocity(xy: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Apply the weights to evenly spaced (N, 2) positions. NaN where the window does not fit.

    Fitting a one-sided window at the ends is possible, but much noisier, so we leave them blank.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    out = np.full_like(xy, np.nan)
    n = len(weights)
    if len(xy) >= n:
        half = n // 2
        windows = np.lib.stride_tricks.sliding_window_view(xy, n, axis=0)  # (N - n + 1, 2, n)
        out[half : len(xy) - half] = windows @ weights
    return out


# ---------------------------------------------------------------------------
# Tracks to speeds
# ---------------------------------------------------------------------------


def cut_tracks(people: pd.DataFrame, max_step: float = MAX_STEP) -> pd.DataFrame:
    """Sort by track and frame, and number the pieces that are safe to differentiate.

    A new ``segment`` starts at a new track, a missing frame, a change from one team to the other
    (an ID switch, or a box around two players) or a step longer than ``max_step``. ``reason`` says
    why, on the first row.

    ``max_step`` is looser than 12 m/s (0.48 m per frame) on purpose. Box jitter alone often moves
    a far-away player that much, and smoothing deals with it. It cannot deal with a box that jumps
    to another player and stays there.

    "Other" labels are ignored when looking for switches, since a player can be mislabelled for a
    few frames. ``identity`` goes up at each switch, so one track can hold two people.
    """
    df = people.sort_values(["track_id", "frame"]).reset_index(drop=True)
    if df.duplicated(["track_id", "frame"]).any():
        raise ValueError("a track has two rows in the same frame")
    track = df.groupby("track_id")
    known = df["team"].where(df["team"] != OTHER)
    known = known.groupby(df["track_id"]).ffill()
    before = known.groupby(df["track_id"]).shift()
    switch = before.notna() & (known != before)
    step = np.hypot(track["pitch_x"].diff(), track["pitch_y"].diff())
    reason = np.select(
        [track.cumcount() == 0, switch, track["frame"].diff() != 1, step > max_step],
        ["start", "switch", "gap", "jump"],
        default="",
    )
    return df.assign(
        segment=(reason != "").cumsum() - 1,
        identity=switch.groupby(df["track_id"]).cumsum(),
        reason=reason,
    )


def add_speeds(
    people: pd.DataFrame,
    fps: float,
    window_s: float = WINDOW_S,
    order: int = 2,
    max_speed: float = MAX_SPEED,
    max_step: float = MAX_STEP,
) -> pd.DataFrame:
    """Add ``vx``, ``vy``, ``speed`` (Savitzky-Golay) and ``speed_base`` (displacement), in m/s.

    Rows off the pitch, or without a position, are dropped first and so count as gaps.
    ``too_fast`` marks rows that had a speed above ``max_speed`` before it was blanked.
    """
    usable = people["on_pitch"].astype(bool) & people[["pitch_x", "pitch_y"]].notna().all(axis=1)
    df = cut_tracks(people[usable], max_step)
    window = window_frames(window_s, fps)
    sg, base = savgol_weights(window, fps, order), displacement_weights(window, fps)
    xy = df[["pitch_x", "pitch_y"]].to_numpy()
    v, vb = np.full((len(df), 2), np.nan), np.full((len(df), 2), np.nan)
    for rows in df.groupby("segment").indices.values():
        v[rows], vb[rows] = filter_velocity(xy[rows], sg), filter_velocity(xy[rows], base)
    speed, speed_base = np.hypot(*v.T), np.hypot(*vb.T)
    too_fast = speed > max_speed  # NaN > x is False
    v[too_fast] = np.nan
    return df.assign(
        vx=v[:, 0],
        vy=v[:, 1],
        speed=np.where(too_fast, np.nan, speed),
        speed_base=np.where(speed_base > max_speed, np.nan, speed_base),
        too_fast=too_fast,
    )


def find_sprints(
    speeds: pd.DataFrame,
    fps: float,
    threshold: float = SPRINT_SPEED,
    min_seconds: float = SPRINT_SECONDS,
) -> pd.DataFrame:
    """Runs of frames at or above ``threshold`` lasting at least ``min_seconds``.

    Every frame of a sprint must be measured. A blank ends the run, so nothing is guessed across
    a gap, and a sprint interrupted by one can be missed.
    """
    df = speeds.sort_values(["track_id", "frame"])
    fast = df["speed"] >= threshold
    new_run = (fast != fast.shift()) | (df["segment"] != df["segment"].shift())
    out = []
    for _, g in df[fast].groupby(new_run.cumsum()[fast]):
        if len(g) >= min_seconds * fps - 1e-9:
            first, last = g.iloc[0], g.iloc[-1]
            out.append(
                (
                    int(first["track_id"]),
                    int(g["team"].mode()[0]),
                    int(first["frame"]),
                    int(last["frame"]),
                    len(g) / fps,
                    g["speed"].max(),
                )
            )
    return pd.DataFrame(out, columns=SPRINT_COLUMNS)


def summarise(speeds: pd.DataFrame, sprints: pd.DataFrame, fps: float) -> pd.DataFrame:
    """One row per person: seconds measured, distance, mean and top speed (m/s), sprints.

    Distance is the sum of speed * dt over measured frames, not the sum of raw steps: jitter
    never cancels in a sum of step lengths, so raw steps make everyone run too far. Blank frames
    add nothing, so read ``distance`` together with ``measured_s`` and ``tracked_s``.
    """
    rows = []
    for (tid, _), g in speeds.groupby(["track_id", "identity"]):
        known = g.loc[g["team"] != OTHER, "team"]
        mine = sprints[(sprints["track_id"] == tid) & sprints["start_frame"].isin(g["frame"])]
        rows.append(
            {
                "track_id": tid,
                "team": int(known.mode()[0]) if len(known) > len(g) / 2 else OTHER,
                "first_frame": g["frame"].min(),
                "last_frame": g["frame"].max(),
                "tracked_s": len(g) / fps,
                "measured_s": g["speed"].notna().sum() / fps,
                "distance": g["speed"].sum() / fps,
                "mean_speed": g["speed"].mean(),
                "top_speed": g["speed"].max(),
                "sprints": len(mine),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Video and command line
# ---------------------------------------------------------------------------


def draw_speeds(source: str | Path, speeds: pd.DataFrame, video_out: str | Path) -> int:
    """Write an mp4 with ID and km/h on each player, "--" where blank. Returns frames written.

    No uncertainty yet: that is Day 6, in ``render.py``.
    """
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    by_frame = dict(tuple(speeds.groupby("frame")))
    last = int(speeds["frame"].max()) if len(speeds) else -1
    n = 0
    while n <= last:
        ok, img = cap.read()
        if not ok:
            break
        for r in by_frame.get(n, speeds.iloc[:0]).itertuples():
            blank = np.isnan(r.speed)
            colour = (170, 170, 170) if blank else (255, 255, 255)
            if not blank and r.speed >= SPRINT_SPEED:
                colour = (0, 190, 255)
            text = f"{r.track_id}: " + ("--" if blank else f"{r.speed * KMH:.0f}")
            cv2.rectangle(img, (round(r.x1), round(r.y1)), (round(r.x2), round(r.y2)), colour, 1)
            org = (round(r.x1) - 8, round(r.y1) - 6)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        writer.write(img)
        n += 1
    cap.release()
    writer.release()
    return n


def video_fps(source: str | Path) -> float:
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    if not fps > 0:
        raise ValueError(f"cannot read the frame rate of {source}, pass --fps")
    return fps


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Speed, distance and sprints from pitch positions.")
    p.add_argument("--pitch", required=True, help="CSV written by src.homography")
    p.add_argument("--source", help="the same video: gives the frame rate, needed for --save-video")
    p.add_argument("--fps", type=float, help="frame rate, if there is no --source")
    p.add_argument("--window", type=float, default=WINDOW_S, help="smoothing window in seconds")
    p.add_argument("--order", type=int, default=2, help="Savitzky-Golay polynomial order")
    p.add_argument("--max-speed", type=float, default=MAX_SPEED, help="blank above this, in m/s")
    p.add_argument("--max-step", type=float, default=MAX_STEP, help="cut at longer steps, in m")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)
    if not args.source and (args.save_video or not args.fps):
        p.error("give --source (or --fps if you do not need the video)")

    fps = args.fps or video_fps(args.source)
    people = pd.read_csv(args.pitch)
    speeds = add_speeds(people, fps, args.window, args.order, args.max_speed, args.max_step)
    sprints = find_sprints(speeds, fps)
    summary = summarise(speeds, sprints, fps)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.pitch).stem.removesuffix("_pitch")
    for name, table in (("speeds", speeds), ("summary", summary), ("sprints", sprints)):
        table.to_csv(out_dir / f"{stem}_{name}.csv", index=False)
    print(f"wrote {stem}_speeds.csv, {stem}_summary.csv and {stem}_sprints.csv to {out_dir}")

    window = window_frames(args.window, fps)
    cuts = speeds["reason"].value_counts()
    print(f"  {fps:g} fps, window {window} frames")
    print("  cuts:", {k: int(cuts.get(k, 0)) for k in ("gap", "switch", "jump")})
    shown = speeds["speed"].notna().mean() if len(speeds) else 0.0
    print(f"  rows with a speed: {shown:.0%}, blanked as too fast: {speeds['too_fast'].sum()}")
    print(f"  noise gain (1/s): raw {np.sqrt(2) * fps:.1f}, ", end="")
    print(f"displacement {noise_gain(displacement_weights(window, fps)):.2f}, ", end="")
    print(f"Savitzky-Golay {noise_gain(savgol_weights(window, fps, args.order)):.2f}")
    print(f"  sprints: {len(sprints)}")
    if len(sprints):
        print(sprints.round(2).to_string(index=False))
    if args.save_video:
        video_out = out_dir / f"{stem}_speeds.mp4"
        print(f"wrote {draw_speeds(args.source, speeds, video_out)} frames to {video_out}")


if __name__ == "__main__":
    main()
