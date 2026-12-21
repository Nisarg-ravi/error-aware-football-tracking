<div align="center">

<img src="assets/mood.jpg" width="160" alt="footballer with a famous haircut"/>

# ⚽ Error-Aware Football Tracking

### *"He ran at 34 km/h!"* … **± how much, though?** 🤔

Everyone's computer vision repo tells you how fast a player ran.<br>
This one tells you **how wrong that number probably is**, where on the pitch, and why.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/detector-YOLO11-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-homography-5C3EE8?logo=opencv&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64)
![status](https://img.shields.io/badge/progress-day%201%20of%207-orange)

</div>

---

## 🎯 The idea in 20 seconds

To turn pixels into metres you need a **homography**: a map from the camera image to the pitch.
If that map is a little off, every speed you compute inherits the error, and it gets **worse
far from the camera**. Then you differentiate positions to get speed, which **amplifies the
noise** (roughly σ·√2 / Δt before smoothing).

So this project:

1. 🎥 builds the usual pipeline: **detect → track → split teams → homography → speed**
2. 📐 measures calibration error against **SoccerNet** annotations
3. 🔬 propagates it to speed error (delta method + Monte Carlo)
4. 📊 shows every stat with an **uncertainty band**, like `19 ± 2 km/h`
5. ✅ checks that the ±1σ bands actually contain the truth ~68% of the time (**coverage check**)

> No band gets shown as meaningful until the coverage check backs it up. 🧪

---

## 👀 Day 1: what the detector sees

<div align="center">
<img src="assets/day1_detection.jpg" width="800" alt="YOLO detections on a wide-angle Bundesliga clip"/>
<br><sub>YOLO11n at 1280 px on a 10 s wide-camera Bundesliga clip (DFL data, via Roboflow's <code>sports</code> repo).</sub>
</div>

| Input size | 👥 People / frame | 😬 Low-confidence boxes | ⚽ Frames with ball |
|---|---|---|---|
| 640 px | 12.7 | 47% | 0 (one "ball" was a player) |
| **1280 px** | **27.6** | **14%** | **75 / 250** |

**Why it matters:** players are ~50 px tall in 1080p. At 640 px, YOLO shrinks them to ~17 px and
misses half of them. The 27.6 includes the bench and linesmen, which get filtered out once the
homography knows where the pitch is (Day 4).

---

## 🗺️ Roadmap

- [x] **Day 1**: setup + YOLO detection, own IoU / NMS, 17 unit tests
- [ ] **Day 2**: ByteTrack (stable player IDs)
- [ ] **Day 3**: team split (KMeans on shirt colours)
- [ ] **Day 4**: homography with my own DLT + reprojection error
- [ ] **Day 5**: speed + Savitzky-Golay smoothing
- [ ] **Day 6**: SoccerNet evaluation, Monte Carlo, uncertainty overlay, coverage check
- [ ] **Day 7**: results, plots, demo GIF

| Stage | Module | Status |
|---|---|---|
| 🔍 Detection (YOLO + own IoU / NMS) | `src/detect.py` | ✅ |
| 🧵 Tracking (ByteTrack) | `src/track.py` | 🔜 |
| 👕 Team split | `src/teams.py` | 🔜 |
| 📐 Homography (DLT) | `src/homography.py` | 🔜 |
| 🏃 Speed / distance | `src/metrics.py` | 🔜 |
| 🎲 Uncertainty | `src/uncertainty.py` | 🔜 |
| 📊 Evaluation | `src/eval.py` | 🔜 |
| 🎨 Overlay | `src/render.py` | 🔜 |

---

## 🚀 Quick start

**No GPU? No problem.** Open `notebooks/colab_day1.ipynb` in Google Colab, switch to a T4 GPU and
run the cells top to bottom.

Locally (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # Linux CPU: see the torch note inside
pytest && ruff check .

# drop a 10-30 s wide-camera clip into data/raw/ (gitignored)
python -m src.detect --source data/raw/clip.mp4 --max-frames 250 --imgsz 1280 --save-video
```

You get `data/out/clip_detections.csv` (frame, box, confidence, class, foot point) and an
annotated `clip_det.mp4`.

---

## 📁 Layout

```
src/        🧠 pipeline modules
tests/      🧪 pytest unit tests
notebooks/  📓 Colab runner + exploration
assets/     🖼️ README images
app/        🌐 optional Streamlit explorer (only once the results exist)
data/       🙈 clips + outputs, gitignored
```

---

## ⚠️ Honest limitations (so far)

- 🏐 A COCO-pretrained detector finds the ball in only ~30% of frames on wide shots, so ball
  speed won't be a headline number.
- 📏 "Ground truth" will be SoccerNet **annotations**, not GPS or optical tracking.
- 🎥 Assumes a tactical (wide) camera. Close-ups and replays break the homography.

---

<div align="center">
<sub>Built one day at a time, with honest commits. ⚽📐</sub>
</div>
