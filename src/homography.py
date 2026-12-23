"""Day 4: pixels to metres with a hand-written DLT, and how wrong that mapping is.

Three steps:

1. **DLT** on hand-clicked keypoints in one frame (at least 4, no 3 of them on one line).
2. **Line refinement**: search for the painted lines near where the current estimate says they
   are, and adjust the homography to fit them. This uses far more of the image than the clicks do.
3. **Follow the camera**: the broadcast camera pans and zooms, so every frame needs its own
   homography. Each frame starts from the previous one and repeats step 2. Because every frame is
   fitted to real paint, small errors do not add up over time.

    python -m src.homography --source data/raw/clip.mp4 --tracks data/out/clip_teams.csv \
        --keypoints calibration/clip_keypoints.csv --save-video

Conventions: pitch coordinates are metres, x along the pitch from the left goal line (0 to 105),
y across it from the far touchline (0) to the near one (68). ``G`` maps pitch to image and
``H = inv(G)`` maps image to pitch. We estimate G, not H, because the measurement noise is in the
image. 105 x 68 m is the usual size, not measured for this stadium.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LENGTH, WIDTH = 105.0, 68.0
BOX_DEPTH, BOX_HALF = 16.5, 20.16  # penalty area
SIX_DEPTH, SIX_HALF = 5.5, 9.16  # goal area
CIRCLE_R, SPOT = 9.15, 11.0
MID_X, MID_Y = LENGTH / 2, WIDTH / 2
ARC_DY = float(np.sqrt(CIRCLE_R**2 - (BOX_DEPTH - SPOT) ** 2))  # where the arc meets the box

H_COLUMNS = [f"h{i}{j}" for i in range(1, 4) for j in range(1, 4)]


def pitch_keypoints() -> dict[str, tuple[float, float]]:
    """Named points you can click. "far" is the side away from the camera."""
    pts = {
        "halfway_far": (MID_X, 0.0),
        "halfway_near": (MID_X, WIDTH),
        "centre": (MID_X, MID_Y),
        "circle_far": (MID_X, MID_Y - CIRCLE_R),
        "circle_near": (MID_X, MID_Y + CIRCLE_R),
    }
    for side, x0, sign in (("left", 0.0, 1), ("right", LENGTH, -1)):
        for end, s, corner_y in (("far", -1, 0.0), ("near", 1, WIDTH)):
            pts[f"{side}_corner_{end}"] = (x0, corner_y)
            pts[f"{side}_box_goal_{end}"] = (x0, MID_Y + s * BOX_HALF)
            pts[f"{side}_box_{end}"] = (x0 + sign * BOX_DEPTH, MID_Y + s * BOX_HALF)
            pts[f"{side}_six_goal_{end}"] = (x0, MID_Y + s * SIX_HALF)
            pts[f"{side}_six_{end}"] = (x0 + sign * SIX_DEPTH, MID_Y + s * SIX_HALF)
            pts[f"{side}_arc_{end}"] = (x0 + sign * BOX_DEPTH, MID_Y + s * ARC_DY)
    return pts


def pitch_line_points(step: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points along every painted line (metres), the line direction at each, and a line number."""
    segments = [
        ((0, 0), (LENGTH, 0)),
        ((0, WIDTH), (LENGTH, WIDTH)),
        ((MID_X, 0), (MID_X, WIDTH)),
    ]
    for x0, sign in ((0.0, 1), (LENGTH, -1)):
        segments.append(((x0, 0), (x0, WIDTH)))
        for depth, half in ((BOX_DEPTH, BOX_HALF), (SIX_DEPTH, SIX_HALF)):
            x1, top, bottom = x0 + sign * depth, MID_Y - half, MID_Y + half
            segments += [((x0, top), (x1, top)), ((x1, top), (x1, bottom))]
            segments.append(((x1, bottom), (x0, bottom)))
    pts, tangents = [], []
    for a, b in segments:
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        n = max(int(np.linalg.norm(b - a) / step), 1)
        t = (np.arange(n) + 0.5) / n
        pts.append(a + t[:, None] * (b - a))
        tangents.append(np.tile((b - a) / np.linalg.norm(b - a), (n, 1)))
    half_arc = np.arctan2(ARC_DY, BOX_DEPTH - SPOT)
    for cx, start, end in (
        (MID_X, 0.0, 2 * np.pi),
        (SPOT, -half_arc, half_arc),
        (LENGTH - SPOT, np.pi - half_arc, np.pi + half_arc),
    ):
        n = int((end - start) * CIRCLE_R / step)
        th = start + (np.arange(n) + 0.5) / n * (end - start)
        pts.append(np.c_[cx + CIRCLE_R * np.cos(th), MID_Y + CIRCLE_R * np.sin(th)])
        tangents.append(np.c_[-np.sin(th), np.cos(th)])
    line_id = np.repeat(np.arange(len(pts)), [len(p) for p in pts])
    return np.vstack(pts), np.vstack(tangents), line_id


# ---------------------------------------------------------------------------
# DLT
# ---------------------------------------------------------------------------


def project(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points: multiply, then divide by the third entry."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ M.T
    return p[:, :2] / p[:, 2:]


def normalising_transform(pts: np.ndarray) -> np.ndarray:
    """Hartley: move the centroid to 0 and scale so the mean distance from it is sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    if d < 1e-12:
        raise ValueError("all points are the same")
    s = np.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography with ``dst ~ M src`` from n >= 4 point pairs, scaled so M[2, 2] = 1.

    Each pair gives two rows of A m = 0. The answer is the right singular vector of A with the
    smallest singular value, i.e. the unit m that minimises |A m|.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("need at least 4 point pairs")
    Ts, Td = normalising_transform(src), normalising_transform(dst)
    x, y = project(Ts, src).T
    u, v = project(Td, dst).T
    o, i = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(x), 9))
    A[0::2] = np.c_[-x, -y, -i, o, o, o, u * x, u * y, u]
    A[1::2] = np.c_[o, o, o, -x, -y, -i, v * x, v * y, v]
    _, s, Vt = np.linalg.svd(A)
    if s[7] < 1e-9 * s[0]:  # a second near-zero singular value: the answer is not unique
        raise ValueError("degenerate points: too many of them are on one line")
    M = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return M / M[2, 2]


def reprojection_error(G: np.ndarray, pitch: np.ndarray, image: np.ndarray) -> dict:
    """Per-point error in pixels (image side) and in metres (pitch side)."""
    return {
        "px": np.linalg.norm(project(G, pitch) - image, axis=1),
        "m": np.linalg.norm(project(np.linalg.inv(G), image) - pitch, axis=1),
    }


def leave_one_out_error(pitch: np.ndarray, image: np.ndarray) -> dict:
    """Error at each point when it was *not* used in the fit.

    The plain reprojection error is optimistic because the fit has seen the points: with exactly 4
    it is always 0, however bad the clicks are.
    """
    px, m = [], []
    for k in range(len(pitch)):
        keep = np.arange(len(pitch)) != k
        e = reprojection_error(dlt(pitch[keep], image[keep]), pitch[[k]], image[[k]])
        px.append(e["px"][0])
        m.append(e["m"][0])
    return {"px": np.array(px), "m": np.array(m)}


# ---------------------------------------------------------------------------
# Line refinement
# ---------------------------------------------------------------------------


@dataclass
class LineFit:
    """Homography of one frame and how well it agrees with the paint that was found."""

    G: np.ndarray
    n_points: int  # line points where paint was found
    visible: int  # line points that should be in the image
    rms_px: float  # distance from found paint to model line, across the line
    rms_m: float

    @property
    def H(self) -> np.ndarray:
        H = np.linalg.inv(self.G)
        return H / H[2, 2]


def is_grass(img: np.ndarray) -> np.ndarray:
    """1.0 where green is the strongest channel by a clear margin over blue, else 0.0."""
    b, g, r = (img[..., k].astype(np.int16) for k in range(3))
    return ((g >= r) & (g > b + 10)).astype(np.float32)


def find_paint(
    img: np.ndarray, G: np.ndarray, pts: np.ndarray, tangents: np.ndarray, search: int | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Look across each projected line for a thin white ridge with grass on both sides.

    The grass test matters: the bottom edge of the advertising boards is also a thin bright line,
    a few pixels from the far touchline. If several ridges pass, the one closest to the
    prediction wins.

    Returns:
        (indices into ``pts``, paint positions (K, 2), unit normals (K, 2), number visible)
    """
    h, w = img.shape[:2]
    search = np.broadcast_to(search, len(pts))
    p = project(G, pts)
    ahead = np.c_[pts, np.ones(len(pts))] @ G[2]
    d = project(G, pts + 0.05 * tangents) - p
    length = np.linalg.norm(d, axis=1)
    ok = (ahead * np.sign(ahead.sum()) > 0) & (length > 1e-6)
    ok &= (p[:, 0] > 5) & (p[:, 0] < w - 5) & (p[:, 1] > 5) & (p[:, 1] < h - 5)
    idx = np.flatnonzero(ok)
    none = np.empty((0, 2))
    if not len(idx):
        return idx, none, none, 0
    normal = np.c_[-d[idx, 1], d[idx, 0]] / length[idx, None]
    # Compare with the grass just outside the line. Lines are 12 cm wide, so ``shift`` is half
    # their width in pixels. Video blur widens them, hence more than 1 * shift. Far lines need a
    # small distance (boards are close behind), near lines a large one.
    across = np.c_[-tangents[idx, 1], tangents[idx, 0]]
    shift = ((project(G, pts[idx] + 0.06 * across) - p[idx]) * normal).sum(axis=1)
    k = np.clip(np.round(2.5 * np.abs(shift) + 2.5), 3, 12).astype(int)
    m = int(search[idx].max()) + 12
    offs = np.arange(-m, m + 1)
    xy = (p[idx, None] + offs[None, :, None] * normal[:, None]).astype(np.float32)
    strip = cv2.remap(img, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)  # black outside the image
    # The smallest channel is high only for white, so grass and coloured boards stay dark.
    white, grass = strip.min(axis=2).astype(np.float64), is_grass(strip)
    cols = np.arange(len(offs))
    left = np.clip(cols - k[:, None], 0, len(offs) - 1)
    right = np.clip(cols + k[:, None], 0, len(offs) - 1)
    sides = np.maximum(*(np.take_along_axis(white, i, axis=1) for i in (left, right)))
    ridge = white - sides
    ridge *= np.take_along_axis(grass, left, axis=1) * np.take_along_axis(grass, right, axis=1)
    ridge[np.abs(offs) > search[idx, None]] = 0
    peak = np.zeros_like(ridge, dtype=bool)
    peak[:, 1:-1] = (ridge[:, 1:-1] >= ridge[:, :-2]) & (ridge[:, 1:-1] >= ridge[:, 2:])
    peak &= ridge > np.maximum(12, 0.5 * ridge.max(axis=1, keepdims=True))
    best = np.where(peak, np.abs(offs), 10**6).argmin(axis=1)
    found = peak.any(axis=1)
    idx, best, white, normal = idx[found], best[found], white[found], normal[found]
    if not len(idx):
        return idx, none, none, int(ok.sum())
    # Sub-pixel position: centre of mass of the brightness above its surroundings.
    near = best[:, None] + np.arange(-4, 5)
    local = np.take_along_axis(white, near, axis=1)
    weight = np.clip(local - local.min(axis=1, keepdims=True), 0, None) ** 2
    centre = (weight * offs[near]).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-9)
    return idx, p[idx] + centre[:, None] * normal, normal, int(ok.sum())


def refine_to_lines(
    img: np.ndarray,
    G: np.ndarray,
    searches: tuple[int, ...] = (14, 14, 8, 8),
    wide: int = 45,
    lines: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> LineFit:
    """Gauss-Newton on the distance between paint and model, measured across the line.

    Only the across-line part is used: sliding along a straight line looks the same, so that
    direction carries no information. Tukey weights ignore matches far from the rest (players'
    socks, advertising). The search narrows each round.

    A line that should be visible but is mostly not found gets one ``wide`` search in the first
    round. Without that, a line outside the normal window is simply never seen, the fit ignores
    it, and the error near it grows unnoticed.
    """
    lines = pitch_line_points() if lines is None else lines
    pts, tangents, line_id = lines
    h, w = img.shape[:2]
    # Work in roughly [-1, 1] on both sides, for the same reason DLT is normalised.
    Tp = np.array([[2 / LENGTH, 0, -1], [0, 2 / LENGTH, -WIDTH / LENGTH], [0, 0, 1]])
    Ti = np.array([[2 / w, 0, -1], [0, 2 / w, -h / w], [0, 0, 1]])
    X = np.c_[pts, np.ones(len(pts))] @ Tp.T
    G = G / G[2, 2]
    for i, search in enumerate(searches):
        idx, paint, normal, visible = find_paint(img, G, pts, tangents, search)
        floor = 1.5  # px
        if i == 0 and wide:
            missing = missing_lines(img.shape, G, lines, idx)
            if missing.any():
                reach = np.where(missing[line_id], wide, search)
                idx, paint, normal, visible = find_paint(img, G, pts, tangents, reach)
                floor = wide / 4.685  # let the far-away matches pull
        if len(idx) < 20:
            raise ValueError(f"only {len(idx)} line points found")
        q = project(Ti, paint)
        M = Ti @ G @ np.linalg.inv(Tp)
        M /= M[2, 2]
        for _ in range(10):
            P = X[idx] @ M.T
            uv = P[:, :2] / P[:, 2:]
            r = ((uv - q) * normal).sum(axis=1)
            # The floor keeps misfits up to 4.685 * floor (7 px) in play. Without it the scale
            # shrinks to the lines that already fit, and a line that does not is thrown away.
            scale = max(1.4826 * np.median(np.abs(r)), floor * 2 / w)
            weight = np.clip(1 - (r / (4.685 * scale)) ** 2, 0, None) ** 2
            along = (uv * normal).sum(axis=1)
            J = np.c_[normal[:, :1] * X[idx], normal[:, 1:] * X[idx], -along[:, None] * X[idx]]
            J = (J / P[:, 2:])[:, :8]  # M[2, 2] stays 1
            sw = np.sqrt(weight)[:, None]
            step = np.linalg.lstsq(J * sw, -(r[:, None] * sw), rcond=None)[0].ravel()
            M += np.r_[step, 0].reshape(3, 3)
            if np.abs(step).max() < 1e-9:
                break
        G = np.linalg.inv(Ti) @ M @ Tp
        G /= G[2, 2]
    return measure_fit(img, G, lines)


def missing_lines(shape: tuple, G: np.ndarray, lines: tuple, found: np.ndarray) -> np.ndarray:
    """True for each line with 20+ points inside the image but paint at under 30% of them."""
    pts, _, line_id = lines
    p = project(G, pts)
    ahead = np.c_[pts, np.ones(len(pts))] @ G[2]
    inside = (ahead * np.sign(ahead.sum()) > 0) & (p > 5).all(axis=1)
    inside &= (p[:, 0] < shape[1] - 5) & (p[:, 1] < shape[0] - 5)
    n = int(line_id.max()) + 1
    expected = np.bincount(line_id[inside], minlength=n)
    got = np.bincount(line_id[found], minlength=n)
    return (expected >= 20) & (got < 0.3 * expected)


def measure_fit(img: np.ndarray, G: np.ndarray, lines: tuple, search: int = 20) -> LineFit:
    """Distance from the model to all paint within ``search`` px, nothing thrown away.

    Scoring only the points the robust fit kept would hide a line that does not fit at all.
    """
    pts, tangents, _ = lines
    idx, paint, normal, visible = find_paint(img, G, pts, tangents, search)
    if not len(idx):
        raise ValueError("no line points found")
    r_px = ((project(G, pts[idx]) - paint) * normal).sum(axis=1)
    diff = project(np.linalg.inv(G), paint) - pts[idx]
    t = tangents[idx]
    r_m = diff[:, 0] * -t[:, 1] + diff[:, 1] * t[:, 0]  # across the painted line, in metres
    rms_px, rms_m = (float(np.sqrt(np.mean(r**2))) for r in (r_px, r_m))
    return LineFit(G, len(idx), visible, rms_px, rms_m)


# ---------------------------------------------------------------------------
# Whole clip
# ---------------------------------------------------------------------------


def load_keypoints(path: str | Path) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    """Read ``frame,name,u,v``. Returns (pitch points, image points, frame number, names)."""
    df = pd.read_csv(path)
    if df["frame"].nunique() != 1:
        raise ValueError("keypoints must all come from one frame")
    names = pitch_keypoints()
    unknown = sorted(set(df["name"]) - set(names))
    if unknown:
        raise ValueError(f"unknown keypoint names {unknown}, choose from {sorted(names)}")
    pitch = np.array([names[n] for n in df["name"]])
    return pitch, df[["u", "v"]].to_numpy(dtype=float), int(df["frame"].iloc[0]), list(df["name"])


def calibrate_clip(source: str | Path, G0: np.ndarray, n_frames: int, start: int = 0):
    """One homography per frame from ``start`` on, as a table.

    A frame where the fit fails keeps no homography (it is missing from the table) and the next
    frame starts from the last good one.
    """
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    lines, G, rows = pitch_line_points(), G0, []
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        if f < start:
            continue
        try:
            fit = refine_to_lines(img, G, lines=lines)
            if not rows:  # clicks are rougher than the previous frame's fit: go round again
                fit = refine_to_lines(img, fit.G, lines=lines)
        except ValueError:
            continue
        G = fit.G
        rows.append([f, *fit.H.ravel(), fit.n_points, fit.visible, fit.rms_px, fit.rms_m])
    cap.release()
    return pd.DataFrame(
        rows, columns=["frame", *H_COLUMNS, "line_points", "line_visible", "rms_px", "rms_m"]
    )


def to_pitch(tracks: pd.DataFrame, calib: pd.DataFrame, margin: float = 1.0) -> pd.DataFrame:
    """Add ``pitch_x``, ``pitch_y`` (metres, from the foot point) and ``on_pitch``.

    ``margin`` keeps players who step just over a line. NaN where the frame has no homography.
    """
    xy = np.full((len(tracks), 2), np.nan)
    H_of = {int(r[0]): r[1:].reshape(3, 3) for r in calib[["frame", *H_COLUMNS]].to_numpy()}
    foot = tracks[["foot_x", "foot_y"]].to_numpy()
    for f, i in tracks.groupby("frame").indices.items():
        if f in H_of:
            xy[i] = project(H_of[f], foot[i])
    x, y = xy.T
    on = (x >= -margin) & (x <= LENGTH + margin) & (y >= -margin) & (y <= WIDTH + margin)
    return tracks.assign(pitch_x=x, pitch_y=y, on_pitch=on)


def draw_calibration(
    source: str | Path, calib: pd.DataFrame, people: pd.DataFrame, video_out: str | Path
) -> int:
    """Write an mp4 with the model lines on the image and a top-down map. Returns frames."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    pts, _, _ = pitch_line_points(0.25)
    s, pad = 5, 15  # map scale in px per metre, and its border
    base = np.full(
        (int(WIDTH * s) + 2 * pad, int(LENGTH * s) + 2 * pad, 3), (50, 110, 50), np.uint8
    )
    for x, y in np.round(pts * s + pad).astype(int):
        cv2.circle(base, (x, y), 1, (230, 230, 230), -1)
    colours = {0: (255, 90, 30), 1: (255, 255, 255), -1: (0, 220, 255)}
    H_of = {int(r[0]): r[1:].reshape(3, 3) for r in calib[["frame", *H_COLUMNS]].to_numpy()}
    by_frame = dict(tuple(people[people["on_pitch"]].groupby("frame")))
    n = 0
    while n <= max(H_of, default=-1):
        ok, img = cap.read()
        if not ok:
            break
        top = base.copy()
        if n in H_of:
            G = np.linalg.inv(H_of[n])
            uv = project(G, pts)
            ahead = np.c_[pts, np.ones(len(pts))] @ G[2]
            ahead = ahead * np.sign(ahead.sum()) > 0
            inside = ahead & (uv > 0).all(axis=1) & (uv[:, 0] < w) & (uv[:, 1] < h)
            for u, v in np.round(uv[inside]).astype(int):
                cv2.circle(img, (u, v), 1, (0, 0, 255), -1)
            for r in by_frame.get(n, people.iloc[:0]).itertuples():
                c = colours[getattr(r, "team", -1)]
                cv2.circle(img, (round(r.foot_x), round(r.foot_y)), 5, c, -1)
                q = (round(r.pitch_x * s + pad), round(r.pitch_y * s + pad))
                cv2.circle(top, q, 6, (0, 0, 0), -1)
                cv2.circle(top, q, 5, c, -1)
        else:
            cv2.putText(top, "no calibration", (150, 180), 0, 1, (0, 0, 255), 2)
        th, tw = top.shape[:2]
        x0 = (w - tw) // 2
        img[h - th - 10 : h - 10, x0 : x0 + tw] = top
        writer.write(img)
        n += 1
    cap.release()
    writer.release()
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Map tracked people from pixels to pitch metres.")
    p.add_argument("--source", required=True)
    p.add_argument("--tracks", required=True, help="CSV from src.teams (or src.track)")
    p.add_argument("--keypoints", required=True, help="CSV with frame,name,u,v")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)

    pitch, image, start, names = load_keypoints(args.keypoints)
    G0 = dlt(pitch, image)
    fit, loo = reprojection_error(G0, pitch, image), leave_one_out_error(pitch, image)
    print(f"keypoints in frame {start}: error when used in the fit | when left out")
    for i, name in enumerate(names):
        print(
            f"  {name:<20} {fit['px'][i]:5.1f} px {fit['m'][i]:5.2f} m |"
            f" {loo['px'][i]:5.1f} px {loo['m'][i]:5.2f} m"
        )

    tracks = pd.read_csv(args.tracks)
    n_frames = int(tracks["frame"].max()) + 1
    calib = calibrate_clip(args.source, G0, n_frames, start)
    out = to_pitch(tracks, calib)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.tracks).stem.removesuffix("_teams").removesuffix("_tracks")
    calib.to_csv(out_dir / f"{stem}_homography.csv", index=False)
    out.to_csv(out_dir / f"{stem}_pitch.csv", index=False)
    print(f"calibrated {len(calib)} of {n_frames - start} frames")
    print(
        f"  line fit: median {calib['rms_px'].median():.2f} px / {calib['rms_m'].median():.3f} m,"
        f" worst frame {calib['rms_px'].max():.2f} px / {calib['rms_m'].max():.3f} m"
    )
    on = out[out["on_pitch"]]
    print(
        f"  people per frame: {len(out) / n_frames:.1f} tracked, {len(on) / n_frames:.1f} on pitch"
    )
    if args.save_video:
        video_out = out_dir / f"{stem}_pitch.mp4"
        print(f"wrote {draw_calibration(args.source, calib, out, video_out)} frames to {video_out}")


if __name__ == "__main__":
    main()
