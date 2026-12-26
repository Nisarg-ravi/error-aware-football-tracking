<div align="center">

<img src="assets/mood.jpg" width="130" alt="footballer with a famous haircut"/>

# ⚽ Error-Aware Football Tracking

### *"He ran at 34 km/h!"* … **± how much, though?** 🤔

Many projects tell you how fast a player ran.<br>
This one also measures **how wrong that number is**, where on the pitch, and why.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/detector-YOLO11-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-homography-5C3EE8?logo=opencv&logoColor=white)
![pytest](https://img.shields.io/badge/tests-126%20unit%20tests-0A9EDC?logo=pytest&logoColor=white)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64)

<img src="assets/demo.gif" width="900" alt="Match clip with a plus-minus band on every player's speed, next to the pitch seen from above"/>
<br><sub>Every speed has a ±1σ band. Grey means "do not trust this one": the band is wider than 3 km/h, or the pitch
lines fit badly. This clip has no reference speeds, so its own bands are carried over from SoccerNet, not checked.</sub>

</div>

---

## 🏆 Results

| Question | Answer |
|---|---|
| How wrong is a speed? | **2.1 km/h mean error** (95% interval 1.9 to 2.3, RMSE 3.0) on 12 SoccerNet clips, for players above 7 km/h |
| How often is there a speed to judge? | For **58%** of the reference speeds. One of the 12 clips lost its calibration and gave none |
| Does ±1σ hold 68% of the errors? | **Yes, 68%** (65 to 71) on clips the band was not fitted on: 11 clips, 87,776 speeds of all sizes |
| Does ±2σ hold 95%? | **No, 90%**. Large misses are more common than a bell curve says |
| Is pixel noise enough to explain the error? | **No.** A band from pixel noise alone holds only 42% |

Three things to know before quoting these numbers:

- The reference speeds come from SoccerNet's **annotations, not GPS**.
- The 2.1 km/h covers only the speeds that were shown. Hard moments are blank more often.
- The band's five error sources were **chosen after looking at all the clips**. Only their sizes were fitted without
  the clip being tested, so new footage could do somewhat worse.

---

## 🎯 How it works

```
video → detect → track → split teams → homography → speed → ± band → overlay
        YOLO11   ByteTrack  KMeans      pixels→metres  Savitzky-Golay
```

| Stage | What is in it | Module |
|---|---|---|
| 🔍 Detection | YOLO11n at 1280 px, own IoU / NMS for study | `src/detect.py` |
| 🧵 Tracking | ByteTrack written from scratch, same IDs as ultralytics' version | `src/track.py` |
| 👕 Teams | KMeans on shirt colour, smoothed over time | `src/teams.py` |
| 📐 Homography | own DLT (Hartley normalisation + SVD), then a fit to the painted lines in every frame | `src/homography.py` |
| 🏃 Speed | Savitzky-Golay over 0.6 s, blank across gaps, team changes and jumps | `src/metrics.py` |
| 🎲 Error propagation | delta method, Monte Carlo, Metrica check | `src/uncertainty.py`, `src/metrica.py` |
| 📊 Evaluation | SoccerNet comparison, tables, plots | `src/soccernet.py`, `src/eval.py`, `src/plots.py` |
| 🎨 Bands and overlay | fitted ± band, coverage check, video | `src/bands.py`, `src/render.py` |
| 🌐 Results page | interactive Plotly charts from the saved results | `app/build_page.py` |

On the demo clip all 250 frames were calibrated, with a median line error of 2.5 px (0.35 m).
The [build log](docs/BUILD_LOG.md) has the measurements, pictures and mistakes of each stage.

---

## 📍 Where on the pitch is the speed wrong?

<div align="center">
<img src="assets/day6_soccernet.png" width="900" alt="Speed error over the pitch, and error against distance outside the visible pitch lines"/>
</div>

| Compared with the SoccerNet reference | Clips | Speed MAE | with equal smoothing | Reference speeds found |
|---|---|---|---|---|
| Labelled boxes, homography from labelled lines, each frame alone | 106 | 2.7 km/h | 2.2 km/h | 65% |
| Labelled boxes, this project's calibration | 12 | 1.9 km/h | 1.5 km/h | 82% |
| **Full pipeline** | 12 | **2.1 km/h** | 1.9 km/h | 58% |

The first row uses more clips than the others, so it is not a like-for-like ranking. SoccerNet's positions were
smoothed with a Gaussian of 6 frames, which the labels do not mention. "Equal smoothing" gives both sides the same
treatment.

What the error depends on:

| Condition | Full pipeline, 12 clips | Labelled lines, 106 clips |
|---|---|---|
| Far / middle / near third | 2.1 / 1.9 / 2.3 km/h | 2.7 / 2.6 / 2.8 km/h |
| Inside the visible pitch lines | 2.0 km/h | 2.3 km/h |
| More than 150 px outside them | **2.6 km/h** | **4.1 km/h** |
| Close-up (under 2.5 cm per pixel) | 2.7 km/h | 4.0 km/h |
| Line fit under 2 px / over 5 px | 1.9 / **4.9** km/h | 2.5 / **6.7** km/h |
| Same person throughout / ID switch or lost box | 2.0 / 2.5 km/h | |

- 📏 **Distance from the camera is not the main problem.** I expected it to be. What hurts more is standing outside
  the area covered by visible lines, where the homography has to extrapolate. That fits the map: midfield has few
  straight lines.
- 🚨 **The line fit works as a warning light.** Over 5 px the speeds are poor. In the full pipeline that is a small
  group (310 speeds, 5 clips).

---

## 🧮 From calibration error to speed error

**1. Pixel to metres.** The homography `H` maps a pixel (u, v) to homogeneous coordinates (X, Y, W), and the pitch
position is x = X/W, y = Y/W. To first order (the delta method), a small pixel error is multiplied by the Jacobian:

```math
J = \frac{1}{W}\begin{pmatrix} h_{11}-x\,h_{31} & h_{12}-x\,h_{32} \\ h_{21}-y\,h_{31} & h_{22}-y\,h_{32} \end{pmatrix},
\qquad \mathrm{Cov}(p) = \sigma_{px}^2\, J J^T
```

**2. Metres to speed.** Every speed filter is a weighted sum of positions, $`v = \sum_i w_i\,p_i`$. If the position noise
σ_p is independent in every frame, then along one axis $`\sigma_v = \sigma_p \sqrt{\sum_i w_i^2}`$. At 25 fps
(Δt = 0.04 s):

| Filter | Noise gain | Value |
|---|---|---|
| Frame to frame | √2 / Δt | 35.4 per second |
| Displacement over 0.6 s | √2 / (14 Δt) | 2.53 per second |
| **Savitzky-Golay, N = 15 frames** | √(12 / (N(N² − 1))) / Δt | **1.49 per second** |

So 10 cm of independent position noise is 12.7 km/h of noise frame to frame, and 0.5 km/h after smoothing.

**3. Real noise is not independent.** With correlation ρ from one frame to the next:

```math
\mathrm{Cov}(v) = \sigma_{px}^2 \sum_{i,j} w_i\,w_j\,\rho^{|i-j|}\,J_i J_j^T
```

The band on the speed is the part along the running direction $`e`$: $`\sigma_v^2 = e^T\,\mathrm{Cov}(v)\,e`$. When ρ = 1 and J
barely changes, the sum nearly cancels because $`\sum_i w_i = 0`$. A fixed calibration mistake moves both ends of a run
together.

**4. Monte Carlo agrees.** 2 px of noise on the 11 clicked points of the demo clip, median over the visible pitch:

| Calibration noise | Position error | Speed error, Monte Carlo | Speed error, formula |
|---|---|---|---|
| New in every frame (ρ = 0) | 0.16 m | 0.63 km/h | 0.63 km/h |
| Drifting (ρ = 0.9) | 0.16 m | **1.00 km/h** | 1.01 km/h |
| One fixed mistake (ρ = 1) | 0.16 m | 0.12 km/h | 0.12 km/h |

<div align="center">
<img src="assets/day6_noise_map.png" width="900" alt="Position and speed error over the pitch from 2 px of calibration noise"/>
</div>

**The same position error can give 8 times more or less speed error.** Knowing how good a homography is in metres is
not enough. You also need to know how its error moves over time.

### Two ablations

| 2 px noise on | Median position error | Median speed error |
|---|---|---|
| All 11 points | 0.12 m | 0.30 km/h |
| 6 points, spread out | 0.17 m | 0.44 km/h |
| 4 points, spread out | 0.19 m | 0.45 km/h |
| 6 points around one penalty box | **1.15 m** | **3.50 km/h** |

Where the points are matters more than how many there are. (This table shows median errors. The table above shows
RMS errors, which are larger for the same noise.)

| Smoothing window | 0.2 s | 0.4 s | **0.6 s (used)** | 1.0 s | 1.6 s | 2.4 s |
|---|---|---|---|---|---|---|
| Speed RMSE, km/h | 4.05 | 1.92 | **1.42** | 0.96 | 0.90 | 1.07 |

This one uses real player paths from [Metrica's open data](https://github.com/metrica-sports/sample-data), filmed by a
virtual copy of the camera with noise I chose. Longer windows remove more noise and flatten more bursts. Here 1.0 to
1.6 s beats the 0.6 s I use. I have not tested that on SoccerNet.

---

## ✅ Can you trust the ±?

First the maths alone, on the Metrica paths with known noise. The textbook band (independent frames) holds **58%** of the
errors. The formula with correlation holds **68%**, as it should.

<div align="center">
<img src="assets/day6_metrica.png" width="900" alt="Coverage of two kinds of error band, and speed error against smoothing window"/>
</div>

Then real errors on SoccerNet, where the same formula fails:

| Band | inside ±1σ (ideal 68%) | inside ±2σ (ideal 95%) |
|---|---|---|
| Pixel noise only (1.5 px, ρ = 0.7, measured beforehand) | **42%** (38 to 46) | 65% |
| Same width for everybody, fitted on the other clips | 68% (65 to 71) | 88% |
| **Five error sources, fitted on the other clips** | **68%** (65 to 71) | 90% |

<div align="center">
<img src="assets/day6_bands.png" width="900" alt="Predicted sigma against observed error, and coverage in each clip"/>
<br><sub>Left: the calibration plot. On the dashed line, the predicted σ matches the observed error.</sub>
</div>

- 🔧 **What was missing.** Pixel noise is only about 5% of σ² in the final band. The rest is
  `σ² = floor² + pixel² + slide² + outside² + speed²`: a constant, the pixel noise, a box whose height changes (sliding
  feet), distance outside the visible lines, and the speed itself.
- 🙈 **How it was tested.** Five factors are fitted so that 68% of the errors fall inside, and each clip is judged with
  factors from the other ten. Single clips range from 61% to 77%.
- 📏 **Average coverage alone proves little.** One constant width also gets 68% overall, but 76% for slow players and 45%
  above 15 km/h. The fitted band holds 68% to 69% in every speed group.
- 🚨 **A lost calibration breaks the band.** With a line fit over 5 px and a shown speed above 7 km/h it holds only 11%
  (380 speeds, 3 clips). Those numbers are always grey.
- 🩶 **Not grey does not mean correct.** Only a third of the errors above 5 km/h have a wide band.

On the demo clip the median band is ±2.2 km/h and 9% of the speeds are grey.

<div align="center">
<img src="assets/day6_overlay.jpg" width="900" alt="One frame of the video with a band on every speed, next to the pitch seen from above"/>
</div>

---

## ⚠️ Honest limitations

**The reference**
- 📏 SoccerNet positions are annotations, not GPS or optical tracking. They also use the bottom of the box as the feet, so
  an error in that idea does not show up in the 2.1 km/h.
- 🧭 On SoccerNet the calibration starts from the labelled lines of one frame, in place of clicks. A fully automatic start
  is not tested.

**The bands**
- 🎚️ They are fitted on 11 SoccerNet broadcast clips. On other footage, the demo clip included, they are carried over, not
  checked.
- 🐛 One player in the demo clip (ID 23) "runs" at a fake 32 km/h when hidden legs come back into view. The number is grey,
  but its band (±7) is still far too narrow.

**When it breaks**
- 🎬 **Camera cuts, close-ups and replays:** a tactical (wide) camera is assumed. The calibration does not recover by itself
  once it loses the pitch.
- 🔍 **Zoom:** close-ups show few lines, and the error goes up (table above).
- 🔀 **Occlusion:** IDs switch or restart when players overlap, and a half-hidden player can produce a fake burst. Top speed
  suffers most, because a maximum picks out the worst error.
- 🏐 **The ball:** found in only about 30% of frames. In the air it is also off the ground plane, where a homography gives
  the wrong position, so no ball speed is reported.
- 🧤 **Goalkeepers** are labelled "other", not assigned to a side.

**The geometry**
- 🔭 A homography cannot model lens distortion. On the demo clip one distortion term would cut the leftover line error by
  about a fifth. The pitch is assumed flat and 105 x 68 m.

**Not done:** automatic pitch keypoints compared with clicked ones, and an offside line with an error band.

---

## 🚀 Quick start

**No GPU? No problem.** Open a notebook in Google Colab, switch to a T4 GPU and run the cells top to
bottom: `notebooks/colab_day6.ipynb` for the error study, `notebooks/colab_day6b.ipynb` for the video with bands.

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

Error study and bands (the first notebook also fetches the Metrica files and a SoccerNet clip):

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

Results page (static, no server needed): `python -m app.build_page` writes it to `public/`. Open `public/index.html` in a
browser to see it.

You get `clip_detections.csv` (frame, box, confidence, class, foot point), `clip_tracks.csv` (the
same plus `track_id`), `clip_teams.csv` (plus `team`),
`clip_pitch.csv` (plus `pitch_x`, `pitch_y` in metres), `clip_homography.csv`, `clip_speeds.csv` (speeds in m/s),
`clip_summary.csv` (one row per person), `clip_sprints.csv` and annotated videos, all in `data/out/`.

The 126 unit tests cover known homographies, constant-speed tracks, synthetic noise with a known σ, and tracker IDs compared
with ultralytics, and check that the results page shows the same numbers as this README.

---

## 📁 Layout

```
src/         🧠 pipeline modules
tests/       🧪 pytest unit tests
notebooks/   📓 Colab runners
calibration/ 📍 clicked keypoints of the demo clip, fitted speed band
docs/        🛠️ build log, Days 1 to 5
assets/      🖼️ README images
app/         🌐 builds the results page from the saved results in app/results/
public/      📈 the finished results page, served by Vercel (settings in vercel.json)
data/        🙈 clips + outputs, gitignored
```

---

## 🙏 Credits

- Reference data: [SoccerNet Game State Reconstruction](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025)
- Player paths: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data)
- Demo clip: DFL Bundesliga data, via Roboflow's [`sports`](https://github.com/roboflow/sports) repo
- The blank rules, displacement baseline and sprint definition follow the idea in
  [pitch-replay](https://github.com/Sujar-Henry/pitch-replay) (MIT). The code is our own.

<div align="center">
<sub>Built one day at a time, with honest commits. ⚽📐</sub>
</div>
