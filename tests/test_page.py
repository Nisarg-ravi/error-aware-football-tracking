import json
import re

import numpy as np
import pandas as pd
import pytest

from app import figures
from app.build_page import PUBLIC, README_NUMBERS, build, clip_data, load

README = (PUBLIC.parent / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("page")
    build(out)
    return out


def test_committed_page_is_up_to_date(page):
    for name in ("index.html", "data.js"):
        new, old = (d.joinpath(name).read_text(encoding="utf-8") for d in (page, PUBLIC))
        assert new == old, f"{name} is old: run python -m app.build_page"


def test_every_file_the_page_needs_exists(page):
    html = (page / "index.html").read_text(encoding="utf-8")
    assert "{{" not in html
    links = re.findall(r'(?:src|href|poster)="([^":]+)"', html)
    assert "demo.mp4" in links
    assert not [name for name in links if not (PUBLIC / name).exists()]


def test_every_chart_has_a_place_and_data(page):
    html = (page / "index.html").read_text(encoding="utf-8")
    data = json.loads((page / "data.js").read_text(encoding="utf-8")[len("window.PAGE = ") : -2])
    assert set(re.findall(r'class="chart" id="([^"]+)"', html)) == set(data["figures"])


def test_headline_numbers_match_the_readme_and_the_results():
    assert not [text for text in README_NUMBERS.values() if text not in README]
    errors, cover = load("soccernet_errors"), load("band_coverage").iloc[0]
    total = errors[(errors["comparison"] == figures.PIPELINE) & (errors["split"] == "all")].iloc[0]
    assert (round(total["mae"], 1), round(total["rmse"], 1), total["clips"]) == (2.1, 3.0, 12)
    assert (round(cover["sigma_in_1"], 2), round(cover["sigma_in_2"], 2)) == (0.68, 0.90)


def test_noise_lines_go_through_the_formula_at_2_px():
    study = load("calibration_noise_map")
    lines = [t for t in figures.noise_lines(study).data if t.mode == "lines"]
    for line, rho in zip(lines, figures.RHO, strict=True):
        assert np.interp(2, line.x, line.y) == pytest.approx(
            study[f"speed_delta_{rho}"].median(), abs=1e-3
        )


def test_clip_data_units_and_blanks():
    rows = pd.DataFrame(
        {
            "frame": [1, 0],
            "track_id": 7,
            "team": 0,
            "pitch_x": 1.0,
            "pitch_y": 2.0,
            "speed": [5.0, np.nan],
            "sigma": [0.5, np.nan],
            "reliable": [True, False],
        }
    )
    p = clip_data(rows)["players"][7]
    assert p["frame"] == [0, 1]
    assert p["v"] == [None, 18.0]
    assert p["label"] == ["--", "18±2"]  # the band is rounded up
    assert p["ok"] == [0, 1]
