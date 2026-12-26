# 🛠️ Build log: Days 1 to 5

How each part of the pipeline was built, what was measured and what went wrong. The error study
and the final results are in the [README](../README.md).

## 👀 Day 1: what the detector sees

<div align="center">
<img src="../assets/day1_detection.jpg" width="800" alt="YOLO detections on a wide-angle Bundesliga clip"/>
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
<img src="../assets/day2_tracking.jpg" width="800" alt="Players with one coloured box and ID number each"/>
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
<img src="../assets/day2_id_switch.jpg" width="800" alt="ID 8 moves from the blue player to the white player during a duel"/>
</div>

---

## 👕 Day 3: which team

<div align="center">
<img src="../assets/day3_teams.jpg" width="800" alt="Boxes coloured by team: blue, white, and yellow for referees and keeper"/>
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
<img src="../assets/day4_homography.jpg" width="800" alt="Pitch model drawn in red over the real lines, with a top-down map of the players"/>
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
<img src="../assets/day5_speeds.jpg" width="800" alt="Players labelled with their ID and speed, two greyed out"/>
<br><sub>ID: speed in km/h. Grey <code>--</code> means "not measured", never zero. The error bands are in the main README.</sub>
</div>

Speed is the slope of a small parabola fitted to 0.6 s of positions (**Savitzky-Golay**). Raw
frame-to-frame speed is unusable: 5.7% of raw steps are above 43 km/h, faster than any footballer.

<div align="center">
<img src="../assets/day5_speed.png" width="800" alt="Speed over time for two players: raw, displacement and Savitzky-Golay"/>
</div>

| Speed method | Noise gain (σ_speed / σ_position) |
|---|---|
| Frame to frame, √2 / Δt | 35.4 per second |
| Displacement over 0.6 s (baseline) | 2.53 per second |
| **Savitzky-Golay over 0.6 s** | **1.49 per second (41% less than the baseline)** |

This is theory for noise that is independent in every frame. **On this clip it is not**: the two
smoothed methods disagree about 1.8 times more than that theory predicts, so √2·σ/Δt style error
bars would be too small. The error study in the main README deals with it.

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
