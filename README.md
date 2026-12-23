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
![status](https://img.shields.io/badge/progress-day%203%20of%207-orange)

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

## 🧵 Day 2: who is who

<div align="center">
<img src="assets/day2_tracking.jpg" width="800" alt="Players with one coloured box and ID number each"/>
</div>

ByteTrack, written from scratch in NumPy/SciPy and tested to give the **same IDs as ultralytics'
version**. Same 10 s clip, same detections, one part switched off at a time:

| Tracker | 🆔 IDs used (fewer = less broken) | ⏱️ Median track length |
|---|---|---|
| No motion model, weak boxes on | 73 | 1.4 s |
| Motion model, strong boxes only | 68 | 1.7 s |
| **Full ByteTrack** | **45** | **5.2 s** |

**Read this carefully:** the clip has no labelled identities, so these numbers show how *broken up*
the tracks are, not how *correct* they are. Checking by eye found a real ID switch. Two players
wrestle, the detector sees one box, and ID 8 goes in on the blue player and comes out on the white
one:

<div align="center">
<img src="assets/day2_id_switch.jpg" width="800" alt="ID 8 moves from the blue player to the white player during a duel"/>
</div>

---

## 👕 Day 3: which team

<div align="center">
<img src="assets/day3_teams.jpg" width="800" alt="Boxes coloured by team: blue, white, and yellow for referees and keeper"/>
</div>

Crop the shirt, drop the grass pixels, run **KMeans (k = 2)** on the colour, then smooth each
player's colour over 25 observations. Anyone far from both team colours is "other" (referee,
goalkeeper).

- 🎯 **4,952 of 4,957** boxes match labels I gave by eye. That covers 39 tracks on **one** clip with
  very different shirts (dark blue against white), and I gave one label per track, so expect worse
  on similar kits.
- 🔀 It catches the **Day 2 ID switch** by itself: ID 8 turns from blue to white. It cannot see swaps
  between teammates.

---

## 🗺️ Roadmap

- [x] **Day 1**: setup + YOLO detection, own IoU / NMS, 17 unit tests
- [x] **Day 2**: ByteTrack from scratch (Kalman + two-stage matching), 17 unit tests
- [x] **Day 3**: team split (KMeans on shirt colours), 10 unit tests
- [ ] **Day 4**: homography with my own DLT + reprojection error
- [ ] **Day 5**: speed + Savitzky-Golay smoothing
- [ ] **Day 6**: SoccerNet evaluation, Monte Carlo, uncertainty overlay, coverage check
- [ ] **Day 7**: results, plots, demo GIF

| Stage | Module | Status |
|---|---|---|
| 🔍 Detection (YOLO + own IoU / NMS) | `src/detect.py` | ✅ |
| 🧵 Tracking (own ByteTrack) | `src/track.py` | ✅ |
| 👕 Team split | `src/teams.py` | ✅ |
| 📐 Homography (DLT) | `src/homography.py` | 🔜 |
| 🏃 Speed / distance | `src/metrics.py` | 🔜 |
| 🎲 Uncertainty | `src/uncertainty.py` | 🔜 |
| 📊 Evaluation | `src/eval.py` | 🔜 |
| 🎨 Overlay | `src/render.py` | 🔜 |

---

## 🚀 Quick start

**No GPU? No problem.** Open `notebooks/colab_day2.ipynb` in Google Colab, switch to a T4 GPU and
run the cells top to bottom.

Locally (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # Linux CPU: see the torch note inside
pytest && ruff check .

# drop a 10-30 s wide-camera clip into data/raw/ (gitignored)
python -m src.detect --source data/raw/clip.mp4 --max-frames 250 --conf 0.1
python -m src.track --detections data/out/clip_detections.csv --source data/raw/clip.mp4 --save-video
python -m src.teams --tracks data/out/clip_tracks.csv --source data/raw/clip.mp4 --save-video
```

You get `clip_detections.csv` (frame, box, confidence, class, foot point), `clip_tracks.csv` (the
same plus `track_id`), `clip_teams.csv` (plus `team`) and annotated videos, all in `data/out/`.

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
- 🔀 IDs still switch or restart when players overlap. Every switch is a fake jump in position, so
  Day 6 breaks speed error down by ID switches.
- 🧤 Goalkeepers are labelled "other", not assigned to a side. Staff in dark clothes can look like the
  blue team until the homography removes everyone off the pitch.
- 📏 "Ground truth" will be SoccerNet **annotations**, not GPS or optical tracking.
- 🎥 Assumes a tactical (wide) camera. Close-ups and replays break the homography.

---

<div align="center">
<sub>Built one day at a time, with honest commits. ⚽📐</sub>
</div>
