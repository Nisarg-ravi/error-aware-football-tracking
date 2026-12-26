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
![status](https://img.shields.io/badge/progress-day%206%20of%207-orange)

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

## 📐 Day 4: pixels to metres

<div align="center">
<img src="assets/day4_homography.jpg" width="800" alt="Pitch model drawn in red over the real lines, with a top-down map of the players"/>
<br><sub>Red dots: where the homography says the lines are. White: where they really are.</sub>
</div>

A **DLT written from scratch** (Hartley normalisation + SVD) on 11 clicked points in one frame, then
a fit to the painted lines in **every** frame, because the camera pans and zooms.

| Check | Result |
|---|---|
| Frames calibrated | 250 / 250 |
| Line error, median frame | **2.5 px / 0.35 m** |
| Line error, worst frame | 3.5 px / 0.74 m |
| Start from 10 or 11 clicks: largest change in any player position | 0.05 m |
| People per frame, before and after the off-pitch filter | 23.4 → 20.9 |

**The clicks alone are not enough.** Leave out the one point near the camera and the near touchline
lands **24 px** away from where it was clicked. A homography is only trustworthy near the points it
was fitted to.

**A better score can mean a worse fit.** An earlier version scored 0.9 px, because it silently
ignored the lines it had missed. The near touchline was about 40 px off. Counting every line made
the score worse (2.5 px) and the calibration right.

---

## 🏃 Day 5: metres to km/h

<div align="center">
<img src="assets/day5_speeds.jpg" width="800" alt="Players labelled with their ID and speed, two greyed out"/>
<br><sub>ID: speed in km/h. Grey <code>--</code> means "not measured", never zero. The error bands come on Day 6.</sub>
</div>

Speed is the slope of a small parabola fitted to 0.6 s of positions (**Savitzky-Golay**). Raw
frame-to-frame speed is unusable: 5.7% of raw steps are above 43 km/h, faster than any footballer.

<div align="center">
<img src="assets/day5_speed.png" width="800" alt="Speed over time for two players: raw, displacement and Savitzky-Golay"/>
</div>

| Speed method | Noise gain (σ_speed / σ_position) |
|---|---|
| Frame to frame, √2 / Δt | 35.4 per second |
| Displacement over 0.6 s (baseline) | 2.53 per second |
| **Savitzky-Golay over 0.6 s** | **1.49 per second (41% less than the baseline)** |

This is theory for noise that is independent in every frame. **On this clip it is not**: the two
smoothed methods disagree about 1.8 times more than that theory predicts, so √2·σ/Δt style error
bars would be too small. Day 6 has to deal with it.

**When no speed is shown:** across a gap in the track, across a team change, across a jump of more
than 1.5 m in one frame, or above 12 m/s. 83% of the player boxes get a speed.

- 🪤 **A speed limit alone is not enough.** ID 4's box jumps 5 m onto another player. After smoothing
  that is 39 km/h, under the limit and believable. The jump rule removes it.
- 🐛 **One fake still gets through.** ID 23 "runs" at 32 km/h, the highest speed in the clip. Really,
  the player's legs were hidden behind an opponent and the box slid down as they came back into view.
- 🏁 **Sprints** (over 7 m/s for at least 1 s): none in this clip.

There is no true speed to compare with here, so these are sanity checks, **not** accuracy. The
blank rules, baseline and sprint definition follow the idea in
[pitch-replay](https://github.com/Sujar-Henry/pitch-replay) (MIT). The code is our own.

---

## 🎲 Day 6: how wrong is the speed, and why?

**Full pipeline against SoccerNet: mean error 2.1 km/h** (95% interval 1.9 to 2.3, RMSE 3.0) for
players moving faster than 7 km/h, on 12 clips picked evenly from the validation and test sets.
It gives a speed for 58% of the reference rows. In one of the 12 clips the calibration got lost and
it gave none.

<div align="center">
<img src="assets/day6_soccernet.png" width="900" alt="Speed error over the pitch, and error against distance outside the visible pitch lines"/>
</div>

| Compared with the SoccerNet reference | Clips | Speed MAE | with equal smoothing | Reference rows found |
|---|---|---|---|---|
| Labelled boxes, homography from labelled lines, each frame alone | 106 | 2.7 km/h | 2.2 km/h | 65% |
| Labelled boxes, our calibration from the pictures | 12 | 1.9 km/h | 1.5 km/h | 82% |
| **Everything ours** | 12 | **2.1 km/h** | 1.9 km/h | 58% |

- 📍 **Distance from the camera is not what matters most.** Far, middle and near thirds are almost the
  same (2.1, 1.9, 2.3 km/h). What hurts is standing *outside the area covered by visible pitch lines*,
  where the homography has to extrapolate: 2.3 km/h inside, 4.1 km/h more than 150 px outside
  (labelled lines, 106 clips). That fits the map: midfield, with few
  straight lines, is the worst part.
- 🔀 **ID switches** or lost boxes within the 0.6 s window: 2.5 km/h, against 2.0 without.
- 🚨 **The line-fit score works as a warning.** Over 5 px, the mean error is 4.9 km/h (only 310 rows, 5 clips).
- 🕵️ **The reference has hidden smoothing.** SoccerNet's positions went through a Gaussian of
  6 frames. The labels do not mention it. I found it by fitting it from their raw positions.
  "Equal smoothing" gives ours the same treatment, so it leaves out that difference.

### Calibration noise to speed noise

A speed is a weighted sum of positions, `v = Σ wᵢ pᵢ`. If the pixel noise has size σ and correlation ρ
from one frame to the next, and `Jᵢ` is d(position)/d(pixel), then

```
Cov(v) = σ² Σᵢⱼ wᵢ wⱼ ρ^|i-j| Jᵢ Jⱼᵀ
```

<div align="center">
<img src="assets/day6_noise_map.png" width="900" alt="Position and speed error over the pitch from 2 px of calibration noise"/>
</div>

With 2 px of noise on the 11 clicked points of my clip (median over the visible pitch):

| Calibration noise | Position error | Speed error, Monte Carlo | Speed error, formula |
|---|---|---|---|
| New in every frame (ρ = 0) | 0.16 m | 0.63 km/h | 0.63 km/h |
| Drifting (ρ = 0.9) | 0.16 m | 1.00 km/h | 1.01 km/h |
| One fixed mistake (ρ = 1) | 0.16 m | **0.12 km/h** | 0.12 km/h |

The same position error gives up to 8 times more or less speed error. A fixed mistake moves both ends of a
run together and nearly cancels. Slow drift is the worst case. Placement of the clicks matters more than
their number: 6 points around one penalty box give almost 7 times the position error of 6 spread out.

### Real runs with noise I choose

[Metrica's open data](https://github.com/metrica-sports/sample-data) has real player paths. I film
them with a virtual copy of my camera, add known pixel noise, and run the normal speed code.

<div align="center">
<img src="assets/day6_metrica.png" width="900" alt="Coverage of two kinds of error band, and speed error against smoothing window"/>
</div>

- With noise as correlated as in my clip, the textbook ±1σ band (independent frames) holds **58%** of the
  errors. The formula above holds **68%**, as a Gaussian band should.
- That test hands the band the true σ and ρ. On real video both must be estimated, so it shows that the
  maths is right, **not** yet that bands on the video are.
- A 1.0 to 1.6 s window beats my 0.6 s here (RMSE 0.9 to 1.0 against 1.4 km/h), at the price of flatter bursts.

### ± on the video, checked against real errors

<div align="center">
<img src="assets/day6_overlay.jpg" width="900" alt="Match with a plus-minus band on every speed, next to the pitch seen from above"/>
<br><sub>Grey: band wider than 3 km/h, or the pitch lines fit worse than 5 px. The fake 32 km/h of ID 23 is grey here.</sub>
</div>

**Coverage on 11 SoccerNet clips (87,776 speeds). A ±1σ band should hold 68% of the errors:**

| Band | inside ±1σ | inside ±2σ (ideal 95%) |
|---|---|---|
| Pixel noise only: 1.5 px, ρ = 0.7, measured on my clip beforehand | **42%** (38 to 46) | 65% |
| Same width for everybody, fitted on the other clips | 68% (65 to 71) | 88% |
| **Five error sources, fitted on the other clips** | **68%** (65 to 71) | 90% |

<div align="center">
<img src="assets/day6_bands.png" width="900" alt="Predicted sigma against observed error, and coverage in each clip"/>
</div>

- ❌ **The formula alone failed.** Its maths is right (Metrica, above), but pixel noise is only a small part of
  the real error: about 5% of σ² in the fitted band.
- 🔧 **So the band adds what is missing**, `σ² = floor² + pixel² + slide² + outside² + speed²`: a constant,
  the pixel noise, a box whose height changes (sliding feet), distance outside the visible lines, and the speed
  itself. Five factors are fitted so that 68% of the errors fall inside.
- 🙈 **Each clip is tested with factors fitted on the other ten.** But I chose the five sources after looking at
  all the clips, so a completely new set could do somewhat worse. Single clips range from 61% to 77%.
- 📏 **A constant width also gets 68% on average**, but it is wrong player by player: 76% for slow ones, 45% above
  15 km/h. The fitted band holds 68% to 69% in every speed group.
- 🎯 **Not Gaussian.** ±2σ holds 90%, not 95%: large misses are more common than a bell curve says.
- 🚨 **A lost calibration breaks the band.** With a line fit over 5 px and a shown speed above 7 km/h, it holds
  only 11% (380 speeds, 3 clips). That is why those numbers are grey whatever their band says.
- 🩶 **Grey catches part of the bad ones.** Wide-band speeds are off by 3.3 km/h on average, the others by 1.4. Only
  a third of the errors above 5 km/h have a wide band.

In my clip the median band is ±2.2 km/h and 9% of the speeds are grey. For ID 23 all fake frames (48 to 58) are
grey, but the band itself (32 ± 7) is still far too narrow: hiding the number is what saves it.

---

## 🗺️ Roadmap

- [x] **Day 1**: setup + YOLO detection, own IoU / NMS, 17 unit tests
- [x] **Day 2**: ByteTrack from scratch (Kalman + two-stage matching), 17 unit tests
- [x] **Day 3**: team split (KMeans on shirt colours), 10 unit tests
- [x] **Day 4**: homography with my own DLT + line fitting + reprojection error, 16 unit tests
- [x] **Day 5**: speed, distance and sprints with Savitzky-Golay smoothing, 25 unit tests
- [x] **Day 6, part 1**: SoccerNet evaluation, Monte Carlo, Metrica check, 21 unit tests
- [x] **Day 6, part 2**: uncertainty overlay, coverage check on real errors, 14 unit tests
- [ ] **Day 7**: results, plots, demo GIF

| Stage | Module | Status |
|---|---|---|
| 🔍 Detection (YOLO + own IoU / NMS) | `src/detect.py` | ✅ |
| 🧵 Tracking (own ByteTrack) | `src/track.py` | ✅ |
| 👕 Team split | `src/teams.py` | ✅ |
| 📐 Homography (DLT) | `src/homography.py` | ✅ |
| 🏃 Speed / distance | `src/metrics.py` | ✅ |
| 🎲 Uncertainty | `src/uncertainty.py`, `src/metrica.py` | ✅ |
| 📊 Evaluation | `src/soccernet.py`, `src/eval.py`, `src/plots.py` | ✅ |
| 🎨 Speed bands + overlay | `src/bands.py`, `src/render.py` | ✅ |

---

## 🚀 Quick start

**No GPU? No problem.** Open `notebooks/colab_day6.ipynb` in Google Colab, switch to a T4 GPU and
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
python -m src.homography --tracks data/out/clip_teams.csv --source data/raw/clip.mp4 \
    --keypoints calibration/clip_keypoints.csv --save-video
python -m src.metrics --pitch data/out/clip_pitch.csv --source data/raw/clip.mp4 --save-video
```

Day 6 (the notebook also fetches the Metrica files and a SoccerNet clip):

```bash
python -m src.uncertainty --keypoints calibration/clip_keypoints.csv
python -m src.metrica --data data/raw/metrica --keypoints calibration/clip_keypoints.csv
python -m src.soccernet --clips data/raw/gsr/SNGS-030 --tracks data/out/img1_teams.csv
python -m src.eval --pairs data/out/*_pairs.csv.gz && python -m src.plots
python -m src.bands --pairs soccernet_pairs_12clips.csv.gz   # optional: refit the band, needs several clips
python -m src.render --source data/raw/clip.mp4 --speeds data/out/clip_speeds.csv \
    --homography data/out/clip_homography.csv                # video with bands
```

The keypoints file belongs to this clip. For another video, click at least 4 (better 8+) named
points in one frame and list them as `frame,name,u,v`. Names are in `pitch_keypoints()`.

You get `clip_detections.csv` (frame, box, confidence, class, foot point), `clip_tracks.csv` (the
same plus `track_id`), `clip_teams.csv` (plus `team`),
`clip_pitch.csv` (plus `pitch_x`, `pitch_y` in metres), `clip_homography.csv`, `clip_speeds.csv` (speeds in m/s),
`clip_summary.csv` (one row per person), `clip_sprints.csv` and annotated videos, all in `data/out/`.

---

## 📁 Layout

```
src/        🧠 pipeline modules
tests/      🧪 pytest unit tests
notebooks/  📓 Colab runner + exploration
calibration/ 📍 clicked keypoints per clip, fitted speed band
assets/     🖼️ README images
app/        🌐 optional Streamlit explorer (only once the results exist)
data/       🙈 clips + outputs, gitignored
```

---

## ⚠️ Honest limitations (so far)

- 🏐 A COCO-pretrained detector finds the ball in only ~30% of frames on wide shots, so ball
  speed won't be a headline number.
- 🔀 IDs still switch or restart when players overlap, and every switch is a fake jump in position.
- 🧤 Goalkeepers are labelled "other", not assigned to a side. Staff in dark clothes can look like the
  blue team but they are off the pitch, so Day 4 filters them out.
- 🏃 A half-hidden player can still produce a fake burst. Top speed suffers most, because a maximum
  picks out the worst error.
- 🧭 On SoccerNet our calibration starts from the labelled lines of one frame, in place of clicks. It
  can lose the pitch when the camera moves to a view with few lines, and it does not recover by itself.
- 📉 The mean error covers only the speeds that were shown. Hard moments are blank more often, so the
  58% belongs next to the 2.1 km/h.
- 🎚️ The speed bands are fitted on SoccerNet broadcast clips. My own clip has no reference, so its bands
  are **carried over, not checked**.
- 📏 The reference is SoccerNet **annotations**, not GPS or optical tracking. It also uses the bottom of
  the box as the feet, so an error in that idea does not show up here.
- 🔍 A homography cannot model **lens distortion**. The straight touchlines are visibly bent here, and
  adding one distortion term cuts the leftover error by about a fifth. The rest is not explained yet.
- 📐 The line error measures agreement with paint, **not** player position error. That needs a reference
  (see Day 6). The pitch is assumed flat and 105 x 68 m.
- 🎥 Assumes a tactical (wide) camera. Close-ups and replays break the homography.

---

<div align="center">
<sub>Built one day at a time, with honest commits. ⚽📐</sub>
</div>
