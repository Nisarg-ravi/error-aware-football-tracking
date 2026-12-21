# Error-Aware Football Tracking

How much speed error does a homography of known quality produce, where on the pitch, and why?

The pipeline (YOLO detection, ByteTrack, team split, pitch homography, speed metrics) is the scaffold.
The contribution is the error propagation study on SoccerNet: calibration error, propagated to
position and speed error, broken down by pitch region, with per-stat uncertainty bands that are
checked for interval coverage.

> Status: Day 1 of 7. Detection works; everything downstream is a stub.
> Headline result, plots and limitations will go here once they exist. No numbers are claimed yet.

## Pipeline

| Stage | Module | Status |
|---|---|---|
| Person / ball detection (pretrained YOLO, own IoU + NMS) | `src/detect.py` | done |
| Tracking (ByteTrack) | `src/track.py` | Day 2 |
| Team split (KMeans on HSV torso crops) | `src/teams.py` | Day 3 |
| Pitch homography (own DLT + reprojection error) | `src/homography.py` | Day 4 |
| Speed / distance (finite differences + Savitzky-Golay) | `src/metrics.py` | Day 5 |
| Uncertainty (delta method, Monte Carlo, coverage) | `src/uncertainty.py` | Day 6 |
| Evaluation vs SoccerNet annotations | `src/eval.py` | Day 6 |
| Overlay rendering | `src/render.py` | Day 6 |

## Setup

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# Linux, CPU only: install CPU torch first (see the comment in requirements.txt)
pip install -r requirements.txt
pytest
ruff check .
```

## Run detection on a clip

Put a short broadcast clip (10 to 30 s is plenty on CPU) in `data/raw/` (gitignored), then:

```bash
python -m src.detect --source data/raw/clip.mp4 --max-frames 250 --save-video
```

Outputs go to `data/out/`: `<clip>_detections.csv` (one row per box: frame, xyxy, conf, COCO class,
foot point) and, with `--save-video`, an annotated `<clip>_det.mp4`.

Default weights are `yolo11n.pt` (COCO-pretrained, downloaded on first run). Classes kept: person (0)
and sports ball (32).

## Layout

```
src/        pipeline modules (detect, track, teams, homography, metrics, uncertainty, eval, render)
tests/      pytest unit tests
notebooks/  exploration only, nothing imported from here
app/        optional Streamlit explorer (only after the README results exist)
data/       clips, annotations, outputs (gitignored)
```

## Known limitations (so far)

- A COCO-pretrained detector is not trained on broadcast football. The ball is small and often
  missed or confused; ball speed will not be a headline metric.
- Ground truth for evaluation will be SoccerNet annotations, not GPS or optical tracking data.
