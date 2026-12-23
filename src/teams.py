"""Day 3: split tracked people into two teams by shirt colour (KMeans, k = 2).

Steps: torso crop -> drop grass pixels -> one colour vector per box -> KMeans -> median colour of
each track over a short window -> nearest team, or "other" if it is close to neither.

    python -m src.teams --tracks data/out/clip_tracks.csv --source data/raw/clip.mp4 --save-video

Team labels are 0 (darker shirts), 1 (lighter shirts) and -1 (other: referees, most goalkeepers,
staff). A goalkeeper is "other" because their shirt matches neither team; nothing here works out
which side they play for.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

OTHER = -1
FEATURES = ["f_a", "f_b", "f_v"]
# OpenCV stores hue as 0-179 (degrees / 2). This band is grass green.
GRASS_HUE = (35, 65)
GRASS_MIN_SAT = 60


def torso_crop(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Shirt part of a person box: 20-50% of the height, middle half of the width."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    rows = slice(max(int(y1 + 0.2 * h), 0), max(int(y1 + 0.5 * h), 0))
    cols = slice(max(int(x1 + 0.25 * w), 0), max(int(x2 - 0.25 * w), 0))
    return img[rows, cols]


def shirt_feature(crop_bgr: np.ndarray, min_pixels: int = 5) -> np.ndarray:
    """Median ``(s cos h, s sin h, v)`` of the non-grass pixels, NaN if there are too few.

    Hue is an angle: 179 and 1 are both red, but far apart as plain numbers. Turning (hue,
    saturation) into a 2D point fixes that. It also makes hue count for little when saturation
    is low, which is right because the hue of a white shirt is noise.
    """
    if crop_bgr.size == 0:
        return np.full(3, np.nan)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    grass = (hsv[:, 0] >= GRASS_HUE[0]) & (hsv[:, 0] <= GRASS_HUE[1]) & (hsv[:, 1] >= GRASS_MIN_SAT)
    hsv = hsv[~grass]
    if len(hsv) < min_pixels:
        return np.full(3, np.nan)
    angle, s, v = np.deg2rad(2 * hsv[:, 0]), hsv[:, 1] / 255, hsv[:, 2] / 255
    return np.median(np.c_[s * np.cos(angle), s * np.sin(angle), v], axis=0)


def extract_features(source: str | Path, tracks: pd.DataFrame) -> np.ndarray:
    """One shirt colour per row of ``tracks``, in the same order, shape (N, 3)."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    out = np.full((len(tracks), 3), np.nan)
    boxes = tracks[["x1", "y1", "x2", "y2"]].to_numpy()
    rows_of = tracks.groupby("frame").indices
    for f in range(int(tracks["frame"].max()) + 1 if len(tracks) else 0):
        ok, img = cap.read()
        if not ok:
            break
        for i in rows_of.get(f, ()):
            out[i] = shirt_feature(torso_crop(img, boxes[i]))
    cap.release()
    return out


def fit_teams(features: np.ndarray, seed: int = 0) -> np.ndarray:
    """The two team colours, shape (2, 3), darker team first.

    KMeans gives the two groups. Each centre is then replaced by the *median* of its group,
    because referees and keepers land in one of the two groups and would drag a mean.
    """
    x = features[np.isfinite(features).all(axis=1)]
    if len(x) < 2:
        raise ValueError("need at least two usable shirt colours")
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(x)
    centres = np.array([np.median(x[labels == k], axis=0) for k in (0, 1)])
    return centres[np.argsort(centres[:, 2])]


def nearest_team(features: np.ndarray, centres: np.ndarray, max_ratio: float = 0.5) -> np.ndarray:
    """Index of the closer team colour, or ``OTHER`` if it is far from both (or NaN).

    "Far" means more than ``max_ratio`` times the distance between the two team colours, so the
    cut-off adapts to how different the shirts are.
    """
    max_dist = max_ratio * np.linalg.norm(centres[0] - centres[1])
    d = np.linalg.norm(features[:, None] - centres[None], axis=2)
    d = np.where(np.isfinite(d), d, np.inf)
    return np.where(d.min(axis=1) <= max_dist, d.argmin(axis=1), OTHER)


def assign_teams(
    tracks: pd.DataFrame,
    features: np.ndarray,
    centres: np.ndarray | None = None,
    window: int = 25,
    max_ratio: float = 0.5,
) -> pd.DataFrame:
    """Add a ``team`` column.

    A single box is noisy (overlaps, motion blur), so each row uses the median colour of its
    track over ``window`` observations around it. One label for the whole track would be steadier
    but would hide ID switches.
    """
    centres = fit_teams(features) if centres is None else centres
    f = pd.DataFrame(features, columns=FEATURES, index=tracks.index)
    f[["track_id", "frame"]] = tracks[["track_id", "frame"]]
    f = f.sort_values(["track_id", "frame"])
    smooth = f.groupby("track_id")[FEATURES].transform(
        lambda s: s.rolling(window, center=True, min_periods=1).median()
    )
    team = pd.Series(nearest_team(smooth.to_numpy(), centres, max_ratio), index=f.index)
    return tracks.assign(team=team)  # aligned on the index


def find_team_switches(tracks: pd.DataFrame, min_frames: int = 10) -> pd.DataFrame:
    """Tracks that change from one team to the other: almost certainly an ID switch.

    Both teams need at least ``min_frames`` rows in a row. A swap between two players of the same
    team cannot be seen this way.
    """
    out = []
    for tid, g in tracks[tracks["team"] != OTHER].groupby("track_id"):
        g = g.sort_values("frame")
        run = (g["team"].diff().fillna(0) != 0).cumsum()
        runs = [r for _, r in g.groupby(run) if len(r) >= min_frames]
        for a, b in zip(runs, runs[1:], strict=False):
            if a["team"].iloc[0] != b["team"].iloc[0]:
                out.append((tid, a["frame"].iloc[-1], b["frame"].iloc[0], a["team"].iloc[0]))
    return pd.DataFrame(out, columns=["track_id", "last_before", "first_after", "team_before"])


def team_colours(centres: np.ndarray) -> dict[int, tuple[int, int, int]]:
    """BGR drawing colour per label: the shirt colour itself, yellow for ``OTHER``."""
    colours = {OTHER: (0, 220, 255)}
    for k, (a, b, v) in enumerate(centres):
        hue = np.rad2deg(np.arctan2(b, a)) % 360 / 2
        # Boost saturation and brightness of coloured shirts so the box stands out on grass.
        s = np.hypot(a, b)
        hsv = (hue, 0, 255) if s < 0.08 else (hue, 220, max(255 * v, 230))
        px = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
        colours[k] = tuple(int(c) for c in px)
    return colours


def draw_teams(
    source: str | Path, tracks: pd.DataFrame, centres: np.ndarray, video_out: str | Path
) -> int:
    """Write an mp4 with boxes in team colours. Returns frames written."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    colours = team_colours(centres)
    by_frame = dict(tuple(tracks.groupby("frame")))
    last = int(tracks["frame"].max()) if len(tracks) else -1
    n = 0
    while n <= last:
        ok, img = cap.read()
        if not ok:
            break
        for r in by_frame.get(n, tracks.iloc[:0]).itertuples():
            c, p = colours[r.team], (round(r.x1), round(r.y1))
            cv2.rectangle(img, p, (round(r.x2), round(r.y2)), c, 2)
            org = (p[0], p[1] - 5)
            cv2.putText(img, str(r.track_id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, str(r.track_id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        writer.write(img)
        n += 1
    cap.release()
    writer.release()
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Split tracked people into two teams.")
    p.add_argument("--tracks", required=True, help="CSV written by src.track")
    p.add_argument("--source", required=True, help="the same video")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--window", type=int, default=25, help="rows in the rolling colour median")
    p.add_argument(
        "--max-ratio", type=float, default=0.5, help="cut-off for 'other', see nearest_team"
    )
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)

    tracks = pd.read_csv(args.tracks)
    features = extract_features(args.source, tracks)
    centres = fit_teams(features)
    out = assign_teams(tracks, features, centres, args.window, args.max_ratio)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.tracks).stem.removesuffix("_tracks")
    csv_path = out_dir / f"{stem}_teams.csv"
    out.to_csv(csv_path, index=False)
    print(f"wrote {len(out)} rows to {csv_path}")
    for k, c in enumerate(centres):
        print(f"  team {k} colour (s cos h, s sin h, v): {np.round(c, 2).tolist()}")
    per_frame = out.groupby("team").size() / out["frame"].nunique()
    print("  people per frame:", {int(k): round(float(v), 1) for k, v in per_frame.items()})
    switches = find_team_switches(out)
    print(f"  tracks that change team (likely ID switches): {len(switches)}")
    if len(switches):
        print(switches.to_string(index=False))
    if args.save_video:
        video_out = out_dir / f"{stem}_teams.mp4"
        print(f"wrote {draw_teams(args.source, out, centres, video_out)} frames to {video_out}")


if __name__ == "__main__":
    main()
