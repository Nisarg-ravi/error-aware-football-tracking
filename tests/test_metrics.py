"""Speed tests on synthetic players whose true speed is known. No video, no network."""

import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    add_speeds,
    cut_tracks,
    displacement_weights,
    filter_velocity,
    find_sprints,
    main,
    noise_gain,
    savgol_weights,
    summarise,
    window_frames,
)

FPS = 25.0


def player(x, y=30.0, track_id=1, team=0, start=0):
    """Pitch table for one track, in the format written by src.homography."""
    x = np.asarray(x, dtype=float)
    return pd.DataFrame(
        {
            "frame": np.arange(len(x)) + start,
            "track_id": track_id,
            "team": team,
            "pitch_x": x,
            "pitch_y": np.broadcast_to(y, len(x)).astype(float),
            "on_pitch": True,
        }
    )


def running(speed, n=60, x0=10.0):
    return x0 + speed * np.arange(n) / FPS


# --- filters ---------------------------------------------------------------


def test_window_is_odd_and_close_to_the_requested_time():
    assert window_frames(0.6, 25) == 15
    assert window_frames(0.6, 30) == 19
    assert window_frames(0.01, 25) == 3
    with pytest.raises(ValueError):
        window_frames(0, 25)


@pytest.mark.parametrize("weights", [savgol_weights(15, FPS), displacement_weights(15, FPS)])
def test_constant_velocity_is_exact_and_ends_are_blank(weights):
    t = np.arange(40) / FPS
    v = filter_velocity(np.c_[3 + 5 * t, 60 - 2 * t], weights)
    assert np.allclose(v[7:-7], [5, -2])
    assert np.isnan(v[:7]).all() and np.isnan(v[-7:]).all()


def test_constant_acceleration_is_exact():
    t = np.arange(40) / FPS
    v = filter_velocity(np.c_[1.5 * t**2, 0 * t], savgol_weights(15, FPS))
    assert np.allclose(v[7:-7, 0], 3 * t[7:-7])


def test_a_constant_calibration_offset_does_not_change_speed():
    w, x = savgol_weights(15, FPS), running(5)
    a = filter_velocity(np.c_[x, x], w)
    b = filter_velocity(np.c_[x + 0.5, x - 3], w)
    assert np.allclose(a, b, equal_nan=True)


def test_savgol_gain_matches_the_formula():
    # Slope of a least-squares line through 2m + 1 points: gain = fps / sqrt(sum of i^2).
    i = np.arange(-7, 8)
    assert noise_gain(savgol_weights(15, FPS)) == pytest.approx(FPS / np.sqrt(np.sum(i**2)))
    assert noise_gain(displacement_weights(15, FPS)) == pytest.approx(np.sqrt(2) * FPS / 14)


@pytest.mark.parametrize("make", [savgol_weights, displacement_weights])
def test_noise_gain_predicts_the_error_for_independent_noise(make):
    sigma, w = 0.1, make(15, FPS)
    noise = np.random.default_rng(0).normal(0, sigma, (200_000, 2))
    v = filter_velocity(noise, w)[7:-7]
    assert v.std() == pytest.approx(noise_gain(w) * sigma, rel=0.02)


def test_noise_gain_is_too_low_for_slowly_drifting_noise():
    # Same size of noise, but each frame's error is mostly the previous one's.
    rng, rho, sigma = np.random.default_rng(0), 0.8, 0.1
    e = np.zeros(100_000)
    kick = rng.normal(0, sigma * np.sqrt(1 - rho**2), len(e))
    for k in range(1, len(e)):
        e[k] = rho * e[k - 1] + kick[k]
    w = savgol_weights(15, FPS)
    v = filter_velocity(np.c_[e, e], w)[7:-7, 0]
    assert e.std() == pytest.approx(sigma, rel=0.05)
    assert v.std() > 1.5 * noise_gain(w) * sigma


# --- cutting tracks --------------------------------------------------------


def test_no_speed_across_a_gap():
    df = player(running(5))
    out = add_speeds(df[df["frame"] != 30], FPS)
    assert out.loc[out["frame"] == 31, "reason"].item() == "gap"
    blank = out.loc[out["speed"].isna(), "frame"].tolist()
    assert blank == [*range(7), *range(23, 30), *range(31, 38), *range(53, 60)]
    assert np.allclose(out["speed"].dropna(), 5)


def test_off_pitch_and_missing_positions_count_as_gaps():
    df = player(running(5))
    df.loc[20, "on_pitch"] = False
    df.loc[40, "pitch_x"] = np.nan
    out = add_speeds(df, FPS)
    assert (out["reason"] == "gap").sum() == 2
    assert len(out) == 58


def test_team_change_cuts_the_track_but_other_does_not():
    df = player(running(5))
    df["team"] = [0] * 20 + [-1] * 5 + [0] * 5 + [1] * 30
    out = cut_tracks(df)
    assert out.loc[out["reason"] == "switch", "frame"].tolist() == [30]
    assert out["identity"].tolist() == [0] * 30 + [1] * 30


def test_team_change_through_other_is_still_a_switch():
    df = player(running(5))
    df["team"] = [0] * 25 + [-1] * 5 + [1] * 30
    assert cut_tracks(df).loc[30, "reason"] == "switch"


def test_jump_is_cut_because_the_speed_limit_alone_misses_it():
    # A box that jumps 4 m to another player and stays there, like ID 4 at frame 225.
    df = player(running(0), y=np.r_[np.full(30, 35.0), np.full(30, 39.0)])
    uncut = add_speeds(df, FPS, max_step=np.inf)
    assert 5 < uncut["speed"].max() < 12  # fake, but believable
    assert add_speeds(df, FPS)["speed"].max() == pytest.approx(0, abs=1e-9)


def test_two_tracks_do_not_mix():
    df = pd.concat([player(running(5), track_id=1), player(running(2), y=50, track_id=2)])
    out = add_speeds(df.sample(frac=1, random_state=0), FPS)
    assert np.allclose(out.groupby("track_id")["speed"].mean(), [5, 2])


def test_duplicate_rows_are_an_error():
    df = player(running(5))
    with pytest.raises(ValueError, match="two rows"):
        add_speeds(pd.concat([df, df]), FPS)


def test_impossible_speed_is_blank_not_clipped():
    out = add_speeds(player(running(14)), FPS)
    assert out["speed"].isna().all() and out["speed_base"].isna().all()
    assert out["vx"].isna().all()
    assert out["too_fast"].sum() == 60 - 14


# --- sprints and distance --------------------------------------------------


@pytest.mark.parametrize(("frames_fast", "expected"), [(24, 0), (25, 1)])
def test_sprint_needs_a_full_second(frames_fast, expected):
    df = player(np.zeros(60)).assign(segment=0, speed=3.0)
    df.loc[10 : 10 + frames_fast - 1, "speed"] = 8.0
    assert len(find_sprints(df, FPS)) == expected


def test_blank_frame_ends_a_sprint():
    df = player(np.zeros(60)).assign(segment=0, speed=8.0)
    df.loc[20, "speed"] = np.nan
    sprints = find_sprints(df, FPS)
    assert sprints[["start_frame", "end_frame"]].values.tolist() == [[21, 59]]


def test_back_to_back_tracks_are_two_sprints():
    df = pd.concat([player(running(8), track_id=1), player(running(8), track_id=2)])
    sprints = find_sprints(add_speeds(df, FPS), FPS)
    assert sprints["track_id"].tolist() == [1, 2]
    assert np.allclose(sprints["top_speed"], 8)


def test_distance_counts_measured_time_only():
    out = add_speeds(player(running(5)), FPS)
    row = summarise(out, find_sprints(out, FPS), FPS).iloc[0]
    assert row["tracked_s"] == pytest.approx(60 / FPS)
    assert row["measured_s"] == pytest.approx(46 / FPS)
    assert row["distance"] == pytest.approx(5 * 46 / FPS)


def test_smoothed_distance_beats_summing_raw_steps():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, (500, 2))
    df = player(running(3, 500) + noise[:, 0], y=30 + noise[:, 1])
    out = add_speeds(df, FPS)
    ok = out["speed"].notna()
    truth = 3 * ok.sum() / FPS
    raw = np.hypot(df["pitch_x"].diff(), df["pitch_y"].diff())[ok.to_numpy()].sum()
    assert out["speed"].sum() / FPS == pytest.approx(truth, rel=0.01)
    assert raw > 1.3 * truth


def test_switched_track_gives_two_people():
    df = player(running(5, 80))
    df["team"] = [0] * 40 + [1] * 40
    out = add_speeds(df, FPS)
    summary = summarise(out, find_sprints(out, FPS), FPS)
    assert summary["team"].tolist() == [0, 1]
    assert summary["measured_s"].tolist() == pytest.approx([26 / FPS] * 2)


def test_command_line_writes_three_tables(tmp_path):
    player(running(8)).to_csv(tmp_path / "clip_pitch.csv", index=False)
    main(["--pitch", str(tmp_path / "clip_pitch.csv"), "--fps", "25", "--out-dir", str(tmp_path)])
    assert len(pd.read_csv(tmp_path / "clip_speeds.csv")) == 60
    assert pd.read_csv(tmp_path / "clip_summary.csv")["sprints"].item() == 1
    assert len(pd.read_csv(tmp_path / "clip_sprints.csv")) == 1
