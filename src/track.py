"""Day 2: ByteTrack written by hand (Kalman prediction + two-stage IoU association).

Takes per-frame detections (the CSV written by ``src.detect``) and adds a ``track_id``, so
YOLO does not have to be re-run to try different tracker settings.
``tests/test_track.py`` checks the Kalman maths, the association rules, and that the IDs agree
with ultralytics' own ByteTrack.

Two choices that matter later for the error study:

* The output box is the **raw matched detection**, not the Kalman-filtered box. Filtering
  correlates errors between frames, and the Day 5/6 formula ``sigma_v = sqrt(2) * sigma_p / dt``
  assumes they are independent. Smoothing happens once, on Day 5, where we can account for it.
* Frames where a player is not detected stay **missing**. Nothing is interpolated here.

Detect with a low confidence first, because stage two needs the weak boxes::

    python -m src.detect --source data/raw/clip.mp4 --conf 0.1 --max-frames 250
    python -m src.track --detections data/out/clip_detections.csv \
        --source data/raw/clip.mp4 --save-video

Reference: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box",
ECCV 2022.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.detect import DETECTION_COLUMNS, PERSON, box_iou

TRACK_COLUMNS = ["frame", "track_id", *DETECTION_COLUMNS[1:]]

# ---------------------------------------------------------------------------
# Kalman filter, constant velocity
# ---------------------------------------------------------------------------
# State (8): [cx, cy, a, h, vcx, vcy, va, vh] with a = width / height, velocities per frame.
# Measurement (4): [cx, cy, a, h]. Noise scales with box height h, so a far (small) player gets
# proportionally smaller pixel noise. The weights are ByteTrack's hand-tuned values, not
# something estimated from our data.

STD_POS = 1.0 / 20
STD_VEL = 1.0 / 160

F = np.eye(8)
F[:4, 4:] = np.eye(4)  # position += velocity * 1 frame
H = np.eye(4, 8)  # we observe the first four state entries


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """(x1, y1, x2, y2) -> (centre x, centre y, width / height, height)."""
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])


def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    """Inverse of :func:`xyxy_to_xyah`."""
    cx, cy, a, h = xyah
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def kalman_init(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start a state from one measurement: velocity 0, with a wide velocity uncertainty."""
    h = z[3]
    p, v = 2 * STD_POS * h, 10 * STD_VEL * h
    return np.r_[z, np.zeros(4)], np.diag(np.square([p, p, 1e-2, p, v, v, 1e-5, v]))


def kalman_predict(x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x' = F x,  P' = F P F^T + Q. Uncertainty always grows here."""
    p, v = STD_POS * x[3], STD_VEL * x[3]
    Q = np.diag(np.square([p, p, 1e-2, p, v, v, 1e-5, v]))
    return F @ x, F @ P @ F.T + Q


def kalman_update(x: np.ndarray, P: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correct the prediction with measurement z.

    S = H P H^T + R,  K = P H^T S^-1,  x' = x + K (z - H x),  P' = P - K S K^T.
    """
    r = STD_POS * x[3]
    R = np.diag(np.square([r, r, 1e-1, r]))
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T  # S and P are symmetric, so this is P H^T S^-1
    P_new = P - K @ S @ K.T
    return x + K @ (z - H @ x), (P_new + P_new.T) / 2


# ---------------------------------------------------------------------------
# Association
# ---------------------------------------------------------------------------


def associate(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list, list]:
    """Minimum-cost one-to-one matching (Hungarian), never pairing above ``max_cost``.

    Costs are clipped at ``max_cost`` before solving, so a forbidden pair costs the same as
    leaving both sides unmatched and cannot distort the other assignments.

    Returns:
        (matches, unmatched_rows, unmatched_cols)
    """
    n, m = cost.shape
    rows, cols = linear_sum_assignment(np.minimum(cost, max_cost))
    matches = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= max_cost]
    used_r, used_c = {r for r, _ in matches}, {c for _, c in matches}
    return (
        matches,
        [r for r in range(n) if r not in used_r],
        [c for c in range(m) if c not in used_c],
    )


@dataclass
class Track:
    """One tracked person. ``lost`` tracks coast on the motion model until matched or dropped."""

    track_id: int
    x: np.ndarray
    P: np.ndarray
    start_frame: int
    last_frame: int
    confirmed: bool = False
    lost: bool = False

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.x[:4])


class ByteTracker:
    """ByteTrack for a single class. Call :meth:`update` once per frame, empty frames included.

    Args:
        high_thresh: detections at or above this go to stage one.
        low_thresh: detections between this and ``high_thresh`` go to stage two only. They can
            continue a track but never start one.
        new_track_thresh: an unmatched stage-one detection needs this score to start a track.
        max_cost: stage-one gate on ``1 - IoU * score``.
        track_buffer: frames a lost track is kept before its ID is retired.
    """

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.5,
        max_cost: float = 0.8,
        track_buffer: int = 30,
    ) -> None:
        if not 0 <= low_thresh <= high_thresh <= 1:
            raise ValueError("need 0 <= low_thresh <= high_thresh <= 1")
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.max_cost = max_cost
        self.track_buffer = track_buffer
        self.tracks: list[Track] = []
        self.frame = 0
        self._next_id = 1

    def _match(
        self, tracks: list[Track], boxes: np.ndarray, det_idx: list[int], max_cost: float, score
    ) -> tuple[list[tuple[Track, int]], list[Track], list[int]]:
        """Match tracks to the detections ``det_idx``. ``score=None`` means plain IoU cost."""
        if not tracks or not det_idx:
            return [], tracks, det_idx
        sim = box_iou(np.array([t.box for t in tracks]), boxes[det_idx])
        if score is not None:
            sim = sim * score[det_idx][None, :]
        matches, free_t, free_d = associate(1.0 - sim, max_cost)
        return (
            [(tracks[r], det_idx[c]) for r, c in matches],
            [tracks[r] for r in free_t],
            [det_idx[c] for c in free_d],
        )

    def update(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Advance one frame.

        Returns:
            One track ID per input detection, or -1 where the detection has no confirmed track.
        """
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if len(boxes) != len(scores):
            raise ValueError(f"{len(boxes)} boxes but {len(scores)} scores")
        self.frame += 1
        ids = np.full(len(boxes), -1, dtype=np.int64)

        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        high = np.flatnonzero(valid & (scores >= self.high_thresh)).tolist()
        low = np.flatnonzero(
            valid & (scores > self.low_thresh) & (scores < self.high_thresh)
        ).tolist()

        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]

        # 0. Predict where each confirmed or lost track should be now.
        for t in confirmed:
            if t.lost:
                t.x[7] = 0.0  # do not let the box height grow or shrink while unseen
            t.x, t.P = kalman_predict(t.x, t.P)

        # 1. Strong detections against all confirmed tracks, lost ones included.
        matched, free, high = self._match(confirmed, boxes, high, self.max_cost, scores)
        # 2. Weak detections against tracks that were still visible in the previous frame.
        visible = [t for t in free if not t.lost]
        matched_low, unseen, _ = self._match(visible, boxes, low, 0.5, None)
        # 3. Leftover strong detections confirm tracks that were born in the previous frame.
        matched_new, stillborn, high = self._match(tentative, boxes, high, 0.7, scores)

        for t, d in matched + matched_low + matched_new:
            t.x, t.P = kalman_update(t.x, t.P, xyxy_to_xyah(boxes[d]))
            t.last_frame, t.lost, t.confirmed = self.frame, False, True
            ids[d] = t.track_id
        for t in unseen:
            t.lost = True

        # 4. Whatever strong detections remain start new tracks.
        born = []
        for d in high:
            if scores[d] < self.new_track_thresh:
                continue
            x, P = kalman_init(xyxy_to_xyah(boxes[d]))
            first = self.frame == 1  # nothing to confirm against on the very first frame
            born.append(Track(self._next_id, x, P, self.frame, self.frame, confirmed=first))
            if first:
                ids[d] = self._next_id
            self._next_id += 1

        drop = {id(t) for t in stillborn}
        drop |= {id(t) for t in self.tracks if self.frame - t.last_frame > self.track_buffer}
        self.tracks = [t for t in self.tracks if id(t) not in drop] + born
        self._drop_duplicates()
        return ids

    def _drop_duplicates(self, min_iou: float = 0.85) -> None:
        """If a visible and a lost track sit on the same person, keep the longer-lived one."""
        seen = [t for t in self.tracks if not t.lost]
        lost = [t for t in self.tracks if t.lost]
        if not seen or not lost:
            return
        iou = box_iou(np.array([t.box for t in seen]), np.array([t.box for t in lost]))
        drop = set()
        for i, j in zip(*np.nonzero(iou > min_iou), strict=True):
            a, b = seen[i], lost[j]
            a_older = a.last_frame - a.start_frame > b.last_frame - b.start_frame
            drop.add(id(b) if a_older else id(a))
        self.tracks = [t for t in self.tracks if id(t) not in drop]


# ---------------------------------------------------------------------------
# Whole clip
# ---------------------------------------------------------------------------


def track_detections(
    df: pd.DataFrame, tracker: ByteTracker | None = None, n_frames: int | None = None
) -> pd.DataFrame:
    """Track the people in a detection table.

    The ball is left out on purpose: it moves further than its own width between frames, so
    its IoU with its previous box is usually 0 (Day 1 self-check).

    Args:
        df: table with ``DETECTION_COLUMNS``.
        tracker: configured tracker, default settings if omitted.
        n_frames: clip length. Only needed if the last frames have no detections at all.

    Returns:
        Table with ``TRACK_COLUMNS``. Detections without a track are dropped.
    """
    tracker = tracker or ByteTracker()
    people = df[df["cls"] == PERSON]
    by_frame = dict(tuple(people.groupby("frame")))
    if n_frames is None:
        n_frames = int(df["frame"].max()) + 1 if len(df) else 0

    out = []
    for f in range(n_frames):  # every frame, so lost tracks age through empty ones too
        g = by_frame.get(f, people.iloc[:0])
        ids = tracker.update(g[["x1", "y1", "x2", "y2"]].to_numpy(), g["conf"].to_numpy())
        out.append(g.assign(track_id=ids)[ids >= 0])
    if not out:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    return pd.concat(out, ignore_index=True)[TRACK_COLUMNS]


def summarise_tracks(tracks: pd.DataFrame, fps: float = 25.0) -> dict[str, float]:
    """Descriptive numbers for one clip.

    None of these measure accuracy: without labelled identities, two swapped players look
    perfect here. They only compare settings on the same clip.
    """
    if tracks.empty:
        return {"ids": 0}
    g = tracks.groupby("track_id")["frame"]
    seen = g.size()
    span = g.max() - g.min() + 1
    return {
        "ids": int(len(seen)),
        "people_per_frame": float(len(tracks) / tracks["frame"].nunique()),
        "median_span_s": float(span.median() / fps),
        "ids_under_1s": int((span < fps).sum()),
        "missing_inside_tracks_pct": float(100 * (1 - seen.sum() / span.sum())),
    }


def draw_tracks(source: str, tracks: pd.DataFrame, video_out: str | Path) -> int:
    """Write an mp4 with one colour and number per track ID. Returns frames written."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    Path(video_out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    by_frame = dict(tuple(tracks.groupby("frame")))
    last = int(tracks["frame"].max()) if len(tracks) else -1
    n = 0
    while n <= last:
        ok, img = cap.read()
        if not ok:
            break
        for r in by_frame.get(n, tracks.iloc[:0]).itertuples():
            # Golden-angle hue steps keep neighbouring IDs visually far apart.
            hsv = np.uint8([[[int(r.track_id * 137.5) % 180, 220, 255]]])
            colour = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
            p1, p2 = (round(r.x1), round(r.y1)), (round(r.x2), round(r.y2))
            cv2.rectangle(img, p1, p2, colour, 2)
            org = (p1[0], p1[1] - 5)
            cv2.putText(img, str(r.track_id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, str(r.track_id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        writer.write(img)
        n += 1
    cap.release()
    writer.release()
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Track people in a detection CSV with ByteTrack.")
    p.add_argument("--detections", required=True, help="CSV written by src.detect")
    p.add_argument("--source", help="the same video, needed for --save-video")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--high-thresh", type=float, default=0.5)
    p.add_argument("--low-thresh", type=float, default=0.1)
    p.add_argument("--new-track-thresh", type=float, default=0.5)
    p.add_argument("--track-buffer", type=int, default=30, help="frames to remember a lost ID")
    p.add_argument("--fps", type=float, default=25.0, help="only used in the printed summary")
    p.add_argument("--out-dir", default="data/out")
    args = p.parse_args(argv)
    if args.save_video and not args.source:
        p.error("--save-video needs --source")

    df = pd.read_csv(args.detections)
    people = df[df["cls"] == PERSON]
    if len(people) and people["conf"].min() >= 0.2:
        print(
            f"note: lowest confidence in this CSV is {people['conf'].min():.2f}. "
            "Re-run src.detect with --conf 0.1 so stage two has weak boxes to use."
        )
    tracker = ByteTracker(
        high_thresh=args.high_thresh,
        low_thresh=args.low_thresh,
        new_track_thresh=args.new_track_thresh,
        track_buffer=args.track_buffer,
    )
    tracks = track_detections(df, tracker)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.detections).stem.removesuffix("_detections")
    csv_path = out_dir / f"{stem}_tracks.csv"
    tracks.to_csv(csv_path, index=False)
    print(f"wrote {len(tracks)} rows to {csv_path}")
    for k, v in summarise_tracks(tracks, args.fps).items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    if args.save_video:
        video_out = out_dir / f"{stem}_tracks.mp4"
        print(f"wrote {draw_tracks(args.source, tracks, video_out)} frames to {video_out}")


if __name__ == "__main__":
    main()
