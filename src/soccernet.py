"""Day 6: our speeds against SoccerNet Game State Reconstruction (GSR) labels.

Data: https://huggingface.co/datasets/SoccerNet/SN-GSR-2025, one folder per 30 s clip with ``img1/``
and ``Labels-GameState.json`` (version 1.3).

**The reference is not GPS.** The labellers drew boxes and pitch lines. SoccerNet fitted a camera to
the lines, projected the bottom middle of each box, and smoothed the result over time. So the
reference shares the "feet = bottom of the box" idea with us, and has errors of its own.

**The smoothing is a Gaussian of 6 frames.** The labels do not say so: we found it by fitting
``bbox_pitch`` from the unsmoothed ``bbox_pitch_raw``, and it reproduces the values. Our 0.6 s
speeds have no such extra step, so part of the gap to the reference is only a difference in
smoothing. Every row therefore has two estimates: ``speed``, what the pipeline reports, and
``speed_matched``, after giving our positions the same Gaussian.

Three comparisons:

* ``labelled lines``: their boxes, our homography from their lines, fitted alone in every frame
* ``our calibration``: their boxes, our line-following calibration from the pictures
* ``full pipeline``: our detector, tracker, team split, calibration and speeds

    python -m src.soccernet --clips data/raw/gsr/valid/SNGS-030 --out-dir data/out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from src.detect import box_iou
from src.eval import depth_band, speed_errors
from src.homography import (
    BOX_DEPTH,
    BOX_HALF,
    LENGTH,
    MID_X,
    MID_Y,
    SIX_DEPTH,
    SIX_HALF,
    WIDTH,
    calibrate_clip,
    to_pitch,
)
from src.metrics import WINDOW_S, add_speeds, filter_velocity, savgol_weights, window_frames
from src.uncertainty import pixel_jacobian

FPS = 25.0
PEOPLE = (1, 2, 3)  # player, goalkeeper, referee
PITCH = 5
BOX = ["x1", "y1", "x2", "y2"]
MOVING = 2.0  # m/s
REFERENCE_SMOOTHING = 6.0  # frames, sigma of the Gaussian behind bbox_pitch

# Straight lines as (axis, value): ("x", 16.5) is the line x = 16.5 m. "top" is the far side.
PITCH_LINES = {
    "Side line top": ("y", 0.0),
    "Side line bottom": ("y", WIDTH),
    "Side line left": ("x", 0.0),
    "Side line right": ("x", LENGTH),
    "Middle line": ("x", MID_X),
}
for _side, _x in (("left", lambda d: d), ("right", lambda d: LENGTH - d)):
    for _name, _depth, _half in (("Big", BOX_DEPTH, BOX_HALF), ("Small", SIX_DEPTH, SIX_HALF)):
        PITCH_LINES[f"{_name} rect. {_side} main"] = ("x", _x(_depth))
        PITCH_LINES[f"{_name} rect. {_side} top"] = ("y", MID_Y - _half)
        PITCH_LINES[f"{_name} rect. {_side} bottom"] = ("y", MID_Y + _half)


def load_labels(path: str | Path) -> tuple[pd.DataFrame, dict[int, dict]]:
    """People as a table in our conventions, and the labelled lines of each frame.

    Their origin is the centre spot, ours is the far left corner. Their first image is 000001, our
    first frame is 0.
    """
    labels = json.loads(Path(path).read_text())
    size = {i["image_id"]: (i["width"], i["height"]) for i in labels["images"]}
    rows, lines = [], {}
    for a in labels["annotations"]:
        frame = int(a["image_id"][-6:]) - 1
        if a["category_id"] == PITCH:
            wh = size[a["image_id"]]
            lines[frame] = {
                name: np.array([[p["x"], p["y"]] for p in pts], dtype=float).reshape(-1, 2) * wh
                for name, pts in a["lines"].items()
            }
        elif a["category_id"] in PEOPLE and a.get("bbox_pitch"):
            b, q = a["bbox_image"], a["bbox_pitch"]
            rows.append(
                (
                    frame,
                    a["track_id"],
                    b["x"],
                    b["y"],
                    b["x"] + b["w"],
                    b["y"] + b["h"],
                    q["x_bottom_middle"] + MID_X,
                    q["y_bottom_middle"] + MID_Y,
                )
            )
    people = pd.DataFrame(rows, columns=["frame", "track_id", *BOX, "pitch_x", "pitch_y"])
    people = people.drop_duplicates(["frame", "track_id"])
    return people.assign(
        foot_x=(people["x1"] + people["x2"]) / 2,
        foot_y=people["y2"],
        team=0,
        on_pitch=on_pitch(people),
    ), lines


def on_pitch(df: pd.DataFrame, margin: float = 1.0) -> pd.Series:
    return df["pitch_x"].between(-margin, LENGTH + margin) & df["pitch_y"].between(
        -margin, WIDTH + margin
    )


def homography_from_lines(lines: dict[str, np.ndarray], rounds: int = 4) -> np.ndarray | None:
    """H (image to pitch) from points that lie *somewhere* on known pitch lines.

    A pixel u on the line l must satisfy l . (H u) = 0: one linear equation in H per point, so the
    solution is a singular vector as in DLT. Dividing each row by the size of H^T l turns the
    algebraic error into a pixel distance. None unless two lines run each way: with fewer the
    answer is not unique (one direction can stretch freely).
    """
    use = {k: v for k, v in lines.items() if k in PITCH_LINES and len(v) >= 2}
    axes = [PITCH_LINES[k][0] for k in use]
    if min(axes.count("x"), axes.count("y")) < 2:
        return None
    Ti = np.array([[1 / 960, 0, -1], [0, 1 / 960, -540 / 960], [0, 0, 1]])
    Tp = np.array([[2 / LENGTH, 0, -1], [0, 2 / LENGTH, -WIDTH / LENGTH], [0, 0, 1]])
    L, U = [], []
    for name, pts in use.items():
        axis, value = PITCH_LINES[name]
        line = np.array([1.0, 0, -value] if axis == "x" else [0, 1.0, -value])
        line = np.linalg.inv(Tp).T @ line
        L += [line / np.hypot(*line[:2])] * len(pts)
        U += list(np.c_[pts, np.ones(len(pts))] @ Ti.T)
    L, U = np.array(L), np.array(U)
    A, weight = np.einsum("ni,nj->nij", L, U).reshape(-1, 9), np.ones(len(L))
    for _ in range(rounds):
        M = np.linalg.svd(A * weight[:, None])[2][-1].reshape(3, 3)
        weight = 1 / np.maximum(np.linalg.norm((L @ M)[:, :2], axis=1), 1e-9)
    H = np.linalg.inv(Tp) @ M @ Ti
    return H / H[2, 2]


def line_error_px(H: np.ndarray, lines: dict[str, np.ndarray]) -> float:
    """RMS distance in pixels from the labelled points to our projected lines."""
    d = []
    for name, pts in lines.items():
        if name in PITCH_LINES and len(pts) >= 2:
            axis, value = PITCH_LINES[name]
            image_line = np.array([1.0, 0, -value] if axis == "x" else [0, 1.0, -value]) @ H
            d.append(np.c_[pts, np.ones(len(pts))] @ image_line / np.hypot(*image_line[:2]))
    return float(np.sqrt(np.mean(np.concatenate(d) ** 2)))


def calibration_from_labels(lines: dict[int, dict]) -> pd.DataFrame:
    """One homography per frame, in the format of ``calibrate_clip``. No smoothing over time."""
    rows = []
    for frame, seen in sorted(lines.items()):
        H = homography_from_lines(seen)
        if H is not None:
            rows.append([frame, *H.ravel(), line_error_px(H, seen)])
    names = [f"h{i}{j}" for i in range(1, 4) for j in range(1, 4)]
    return pd.DataFrame(rows, columns=["frame", *names, "rms_px"])


def match_people(ours: pd.DataFrame, theirs: pd.DataFrame, min_iou: float = 0.5) -> np.ndarray:
    """Their track_id for each of our rows, -1 without a match. One to one in every frame."""
    out = np.full(len(ours), -1)
    rows_of = theirs.groupby("frame").indices
    a, b = ours[BOX].to_numpy(dtype=float), theirs[BOX].to_numpy(dtype=float)
    ids = theirs["track_id"].to_numpy()
    for frame, i in ours.groupby("frame").indices.items():
        j = rows_of.get(frame)
        if j is None:
            continue
        iou = box_iou(a[i], b[j])
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= min_iou
        out[i[r[ok]]] = ids[j[c[ok]]]
    return out


def matched_speed(speeds: pd.DataFrame, sigma: float = REFERENCE_SMOOTHING) -> np.ndarray:
    """Speed after smoothing our positions the way the reference was. Blank where ``speed`` is."""
    w = savgol_weights(window_frames(WINDOW_S, FPS), FPS)
    xy = speeds[["pitch_x", "pitch_y"]].to_numpy()
    out = np.full(len(speeds), np.nan)
    for i in speeds.groupby("segment").indices.values():
        smooth = gaussian_filter1d(xy[i], sigma, axis=0)
        out[i] = np.linalg.norm(filter_velocity(smooth, w), axis=1)
    return np.where(speeds["speed"].isna(), np.nan, out)


def outside_lines_px(df: pd.DataFrame, lines: dict[int, dict]) -> np.ndarray:
    """How far each foot point is outside the area spanned by the visible pitch lines, in pixels.

    0 inside the convex hull of the labelled points. Outside it, the homography extrapolates.
    """
    out = np.full(len(df), np.nan)
    foot = df[["foot_x", "foot_y"]].to_numpy(dtype=np.float32)
    for frame, i in df.groupby("frame").indices.items():
        pts = [v for k, v in lines.get(frame, {}).items() if k in PITCH_LINES and len(v)]
        if pts:
            hull = cv2.convexHull(np.concatenate(pts).astype(np.float32))
            inside = [cv2.pointPolygonTest(hull, tuple(map(float, q)), True) for q in foot[i]]
            out[i] = np.maximum(-np.array(inside), 0)
    return out


def compare(
    ours: pd.DataFrame, theirs: pd.DataFrame, calib: pd.DataFrame, lines: dict[int, dict]
) -> pd.DataFrame:
    """Pair our speeds with the reference speeds of the matched person, with the details we need.

    ``ours`` needs ``ref_id``. ``mixed`` marks windows in which our track sits on more than one
    labelled person, or on nobody for a while: an ID switch, or a box on the wrong thing.
    """
    est = add_speeds(ours, FPS)
    est["speed_matched"] = matched_speed(est)
    half = window_frames(WINDOW_S, FPS) // 2
    est = est.sort_values(["track_id", "frame"]).reset_index(drop=True)
    change = (est["ref_id"] != est.groupby("track_id")["ref_id"].shift()).cumsum()
    run = est.groupby(change)["frame"]
    pure = (est["frame"] - run.transform("min") >= half) & (
        run.transform("max") - est["frame"] >= half
    )
    ref = add_speeds(theirs, FPS)[["frame", "track_id", "pitch_x", "pitch_y", "vx", "vy", "speed"]]
    ref.columns = ["frame", "ref_id", "ref_x", "ref_y", "ref_vx", "ref_vy", "ref_speed"]
    out = est.assign(mixed=~pure).merge(ref, on=["frame", "ref_id"], how="inner")
    H = calib.set_index("frame")[[c for c in calib if c[0] == "h" and len(c) == 3]]
    J = np.full(len(out), np.nan)
    for frame, i in out.groupby("frame").indices.items():
        jac = pixel_jacobian(
            H.loc[frame].to_numpy().reshape(3, 3), out.loc[i, ["foot_x", "foot_y"]].to_numpy()
        )
        J[i] = np.sqrt(np.abs(np.linalg.det(jac)))
    rms = out["frame"].map(calib.set_index("frame")["rms_px"])
    return out.assign(
        m_per_px=J,
        outside_px=outside_lines_px(out, lines),
        line_rms_px=rms,
        depth=depth_band(out["ref_y"]),
        position_error=np.hypot(out["pitch_x"] - out["ref_x"], out["pitch_y"] - out["ref_y"]),
    )


def moving_reference_rows(people: pd.DataFrame) -> int:
    """How many reference speeds above ``MOVING`` the clip has: the most we could find."""
    return int((add_speeds(people, FPS)["speed"] > MOVING).sum())


def run_clip(folder: str | Path, tracks: pd.DataFrame | None) -> pd.DataFrame:
    """All comparisons for one clip. ``tracks`` comes from src.teams. None skips the images."""
    folder = Path(folder)
    people, lines = load_labels(folder / "Labels-GameState.json")
    boxes = people.assign(ref_id=people["track_id"])
    from_labels = calibration_from_labels(lines)
    out = []

    def add(name: str, rows: pd.DataFrame, calib: pd.DataFrame) -> None:
        if len(calib):
            out.append(compare(to_pitch(rows, calib), people, calib, lines).assign(comparison=name))

    add("labelled lines", boxes, from_labels)
    if tracks is not None and len(from_labels):
        # The labelled lines of ONE frame stand in for the clicks. After that only the pictures.
        start = int(from_labels["frame"].iloc[0])
        H0 = from_labels.iloc[0, 1:10].to_numpy(dtype=float).reshape(3, 3)
        n = int(people["frame"].max()) + 1
        calib = calibrate_clip(folder / "img1" / "%06d.jpg", np.linalg.inv(H0), n, start)
        add("our calibration", boxes, calib)
        add("full pipeline", tracks.assign(ref_id=match_people(tracks, people)), calib)
    if not out:
        return pd.DataFrame()
    return pd.concat(out).assign(clip=folder.name, ref_rows=moving_reference_rows(people))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Speed error against SoccerNet GSR labels.")
    p.add_argument("--clips", nargs="+", required=True, help="SNGS-xxx folders")
    p.add_argument("--tracks", help="CSV from src.teams, for a single clip: runs the full pipeline")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)
    if args.tracks and len(args.clips) != 1:
        p.error("--tracks belongs to one clip")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(args.tracks) if args.tracks else None
    for clip in args.clips:
        pairs = run_clip(clip, tracks)
        if not len(pairs):
            print(f"{Path(clip).name}: no frame with two labelled lines each way")
            continue
        pairs.to_csv(out_dir / f"{Path(clip).name}_pairs.csv.gz", index=False)
        for name, g in pairs[pairs["ref_speed"] > MOVING].groupby("comparison"):
            e = speed_errors(g["speed"], g["ref_speed"])
            m = speed_errors(g["speed_matched"], g["ref_speed"])["mae"]
            print(
                f"{Path(clip).name} {name:<16} n {e['n']:6d}  MAE {e['mae']:5.2f}  "
                f"RMSE {e['rmse']:5.2f} km/h  MAE with equal smoothing {m:5.2f}"
            )


if __name__ == "__main__":
    main()
