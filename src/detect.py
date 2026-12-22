"""Day 1: person/ball detection with a pretrained YOLO, plus IoU and NMS written by hand.

The YOLO model already runs its own NMS internally (end-to-end models like YOLO26 skip it).
``box_iou`` and ``nms`` exist here so the maths is ours and testable;
``tests/test_detect.py`` checks them on synthetic boxes and against ``torchvision.ops.nms``.

Box convention everywhere: ``xyxy`` in pixels, continuous coordinates, so a box
``(x1, y1, x2, y2)`` has area ``(x2 - x1) * (y2 - y1)`` (no ``+1``).

Run on a clip::

    python -m src.detect --source data/raw/clip.mp4 --max-frames 250 --save-video
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

# COCO class ids used by the pretrained ultralytics detectors.
PERSON = 0
SPORTS_BALL = 32

DETECTION_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "conf", "cls", "foot_x", "foot_y"]


# ---------------------------------------------------------------------------
# Geometry: IoU and NMS
# ---------------------------------------------------------------------------


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of each xyxy box. Degenerate boxes (x2 < x1 or y2 < y1) get area 0."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return w * h


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes.

    Args:
        a: (N, 4) boxes.
        b: (M, 4) boxes.

    Returns:
        (N, M) array, ``iou[i, j] = |a_i ∩ b_j| / |a_i ∪ b_j|``, in [0, 1].
        Pairs whose union is 0 (two zero-area boxes) get IoU 0.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)

    # Intersection rectangle via broadcasting: (N, 1) against (1, M).
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)

    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Greedy non-maximum suppression.

    Repeatedly keep the highest-scoring remaining box and drop every remaining box whose
    IoU with it is strictly greater than ``iou_threshold`` (same rule as
    ``torchvision.ops.nms``).

    Returns:
        Indices of kept boxes, sorted by decreasing score.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if boxes.shape[0] != scores.shape[0]:
        raise ValueError(f"{boxes.shape[0]} boxes but {scores.shape[0]} scores")

    order = np.argsort(-scores, kind="stable")  # ties: lower index first
    keep: list[int] = []
    while order.size > 0:
        best = order[0]
        keep.append(int(best))
        rest = order[1:]
        ious = box_iou(boxes[best], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float = 0.5
) -> np.ndarray:
    """Class-aware NMS: boxes of different classes never suppress each other.

    Trick (also used by torchvision and ultralytics): shift each class's boxes by
    ``class_id * (max_coord + 1)`` so boxes from different classes cannot overlap, then run
    a single plain NMS. A player box can therefore never suppress the ball box inside it.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    classes = np.asarray(classes).reshape(-1)
    offset = classes.astype(np.float64)[:, None] * (boxes.max() + 1.0)
    return nms(boxes + offset, scores, iou_threshold)


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box, shape (N, 2).

    The feet are (roughly) on the pitch plane, which is what the Day 4 homography maps.
    The box centre is about 0.9 m above the ground and would be biased after projection.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]], axis=1)


def detections_to_frame(
    frame_idx: int, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray
) -> pd.DataFrame:
    """Pack one frame's detections into a tidy DataFrame (one row per box)."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    feet = foot_points(xyxy)
    return pd.DataFrame(
        {
            "frame": np.full(len(xyxy), frame_idx, dtype=np.int64),
            "x1": xyxy[:, 0],
            "y1": xyxy[:, 1],
            "x2": xyxy[:, 2],
            "y2": xyxy[:, 3],
            "conf": np.asarray(conf, dtype=np.float64).reshape(-1),
            "cls": np.asarray(cls).reshape(-1).astype(np.int64),
            "foot_x": feet[:, 0],
            "foot_y": feet[:, 1],
        },
        columns=DETECTION_COLUMNS,
    )


# ---------------------------------------------------------------------------
# YOLO inference
# ---------------------------------------------------------------------------


def _source_fps(source: str, default: float) -> float:
    import cv2

    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps if fps and fps > 0 else default


def run_detection(
    source: str,
    weights: str = "yolo11n.pt",
    classes: tuple[int, ...] = (PERSON, SPORTS_BALL),
    conf: float = 0.25,
    iou: float = 0.7,
    imgsz: int = 1280,
    device: str = "cpu",
    max_frames: int | None = None,
    video_out: str | Path | None = None,
    default_fps: float = 25.0,
) -> pd.DataFrame:
    """Run a pretrained ultralytics YOLO over a video (or image folder) frame by frame.

    Args:
        source: anything ``YOLO.predict`` accepts (video path, image dir, glob).
        weights: ultralytics weight name; downloaded on first use. Default ``yolo11n.pt``
            uses classic NMS, so ``iou`` matters. ``yolo26n.pt`` is end-to-end (NMS-free):
            ultralytics skips NMS for it and ``iou`` has no effect.
        classes: COCO class ids to keep (default: person and sports ball).
        conf: confidence threshold.
        iou: IoU threshold of YOLO's internal NMS. Set explicitly (ultralytics' predict
            default is 0.5) because 0.5 can delete a half-occluded player; see tests.
        max_frames: stop after this many frames (CPU-friendly smoke runs).
        video_out: if given, write an annotated mp4 here.

    Returns:
        DataFrame with ``DETECTION_COLUMNS``.
    """
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    results = model.predict(
        source=source,
        stream=True,  # generator: one Results per frame, constant memory
        classes=list(classes),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    writer = None
    frames: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    try:
        for n, r in enumerate(results):
            if max_frames is not None and n >= max_frames:
                break
            b = r.boxes
            frames.append(
                detections_to_frame(
                    n, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
                )
            )
            if video_out is not None:
                annotated = r.plot()  # BGR uint8, same size as the input frame
                if writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    fps = _source_fps(str(source), default_fps)
                    Path(video_out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(video_out), fourcc, fps, (w, h))
                writer.write(annotated)
    finally:
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - t0
    n_frames = len(frames)
    if n_frames:
        print(f"{n_frames} frames in {elapsed:.1f}s ({n_frames / elapsed:.1f} FPS on {device})")
    if not frames:
        return pd.DataFrame(columns=DETECTION_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class detection counts per frame (mean, min, max) and mean confidence."""
    if df.empty:
        return pd.DataFrame()
    n_frames = df["frame"].nunique()
    per_frame = df.groupby(["frame", "cls"]).size().unstack(fill_value=0)
    out = pd.DataFrame(
        {
            "mean_per_frame": per_frame.sum() / n_frames,
            "min_per_frame": per_frame.min(),
            "max_per_frame": per_frame.max(),
            "mean_conf": df.groupby("cls")["conf"].mean(),
        }
    )
    out.index.name = "cls"
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run pretrained YOLO detection on a clip.")
    p.add_argument("--source", required=True, help="video file, image folder or glob")
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (ignored by yolo26)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=1280, help="players ~50 px tall in 1080p")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out-dir", default="data/out")
    p.add_argument("--save-video", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem or "source"
    df = run_detection(
        args.source,
        weights=args.weights,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        max_frames=args.max_frames,
        video_out=out_dir / f"{stem}_det.mp4" if args.save_video else None,
    )
    csv_path = out_dir / f"{stem}_detections.csv"
    df.to_csv(csv_path, index=False)
    print(f"wrote {len(df)} detections to {csv_path}")
    print(summarise(df).round(2).to_string())


if __name__ == "__main__":
    main()
