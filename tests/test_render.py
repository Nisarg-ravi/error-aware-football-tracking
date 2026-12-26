import cv2
import numpy as np
import pandas as pd

from src.render import GREY, add_bands, draw_match, label, render
from tests.test_bands import runner

K = np.array([0.2, 0.6, 0.2, 0.2, 0.13])


def test_label_rounds_the_band_up_and_shows_blanks():
    assert label(19.2 / 3.6, 2.1 / 3.6) == "19+3"
    assert label(19.2 / 3.6, 2.0 / 3.6) == "19+2"
    assert label(np.nan, 0.5) == label(5.0, np.nan) == "--"


def test_reliable_needs_a_narrow_band():
    speeds, calib = runner()
    ok = add_bands(speeds, calib, K, 25.0, max_sigma=100)
    assert (ok["reliable"] == speeds["speed"].notna()).all()
    assert not add_bands(speeds, calib, K, 25.0, max_sigma=0.01)["reliable"].any()


def test_without_calibration_nothing_is_reliable():
    speeds, calib = runner()
    out = add_bands(speeds, calib[calib["frame"] < 20], K, 25.0, max_sigma=100)
    assert not out.loc[out["frame"] >= 20, "reliable"].any()


def test_unreliable_player_is_drawn_in_grey():
    row = {"track_id": 1, "team": 0, "x1": 600, "y1": 400, "x2": 660, "y2": 520,
           "speed": 5.0, "sigma": 2.0, "reliable": False}  # fmt: skip
    img = draw_match(np.zeros((1080, 1920, 3), np.uint8), pd.DataFrame([row]))
    assert tuple(int(c) for c in img[320, 400]) == GREY


def test_render_writes_every_frame(tmp_path):
    speeds, calib = runner(20)
    source = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1920, 1080))
    for _ in range(20):
        w.write(np.zeros((1080, 1920, 3), np.uint8))
    w.release()
    out = tmp_path / "out.mp4"
    assert render(source, add_bands(speeds, calib, K, 25.0), out) == 20
    cap = cv2.VideoCapture(str(out))
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (1920, 720)
