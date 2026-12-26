"""Plotly figures of the results page. Every number comes from the CSVs in ``app/results``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.homography import LENGTH, WIDTH, pitch_line_points

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, RULE = "#16211b", "#5a675f", "#dfe5e0"
BLUES = ["#e6f1fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
PIPELINE, LABELLED = "full pipeline", "labelled lines"
RHO = {"0": "new in every frame", "0.9": "drifting", "1": "one fixed mistake"}
MAP_SIGMA_PX = 2.0  # calibration_noise_map.csv was made with this much noise


def base_figure(height: int, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="none",
        height=height,
        margin={"l": 55, "r": 15, "t": 12, "b": 50},
        font={"family": "system-ui, sans-serif", "size": 13, "color": INK},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        hoverlabel={"bgcolor": "white", "font": {"color": INK}},
        dragmode=False,
    )
    axis = {"gridcolor": RULE, "zeroline": False, "ticks": "outside", "ticklen": 6,
            "tickcolor": "rgba(0,0,0,0)", "automargin": True}  # fmt: skip
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig.update_layout(**layout)


def pitch_lines(colour: str) -> go.Scatter:
    """All painted lines as one trace, with a gap after each line."""
    pts, _, line_id = pitch_line_points(step=0.5)
    x, y = [], []
    for k in np.unique(line_id):
        line = pts[line_id == k].round(2)
        x += [*line[:, 0].tolist(), None]
        y += [*line[:, 1].tolist(), None]
    return go.Scatter(
        x=x, y=y, mode="lines", line={"color": colour, "width": 1}, hoverinfo="skip",
        showlegend=False,
    )  # fmt: skip


def pitch_figure(height: int, bottom: int = 5) -> go.Figure:
    """Pitch seen from above. The far touchline is at the top, as in the video."""
    fig = base_figure(height, margin={"l": 5, "r": 5, "t": 5, "b": bottom})
    fig.update_xaxes(range=[-2, LENGTH + 2], visible=False, constrain="domain")
    fig.update_yaxes(
        range=[WIDTH + 2, -2], visible=False, scaleanchor="x", constrain="domain", automargin=False
    )
    return fig


def heat_trace(x, y, z, zmax: float, hover: str, custom=None, title: str = "km/h") -> go.Heatmap:
    return go.Heatmap(
        x=list(x), y=list(y), z=list(z), customdata=custom, zmin=0, zmax=zmax, colorscale=BLUES,
        hovertemplate=hover, hoverongaps=False, xgap=1, ygap=1,
        colorbar={"title": {"text": title, "side": "top"}, "orientation": "h", "thickness": 10,
                  "len": 0.6, "y": -0.02, "yanchor": "top", "ticks": ""},
    )  # fmt: skip


def error_map(squares: pd.DataFrame) -> go.Figure:
    """Mean speed error in 7.5 m squares, one trace per comparison. The page shows one at a time."""
    fig = pitch_figure(430, bottom=55)
    for name in (PIPELINE, LABELLED):
        d = squares[squares["comparison"] == name]
        fig.add_trace(
            heat_trace(
                d["x"], d["y"], d["mae"].round(2), 5,
                "<b>%{z:.1f} km/h</b> mean error<br>%{customdata[0]} speeds from "
                "%{customdata[1]} clips<extra></extra>",
                custom=d[["n", "clips"]].to_numpy().tolist(),
            ).update(visible=name == PIPELINE)
        )  # fmt: skip
    return fig.add_trace(pitch_lines("#44524a"))


def conditions(errors: pd.DataFrame) -> go.Figure:
    """Dot plot of the error in every condition, grouped under its heading."""
    headings = {
        "outside the visible lines": "Distance outside the visible lines",
        "line fit error": "How well the pitch lines fit",
        "zoom": "Zoom",
        "distance from camera": "Third of the pitch",
        "tracker": "Tracker",
    }
    rows, ticks, notes, y = {}, [], [], 0.0
    for split, heading in headings.items():
        notes.append((y, heading))
        for value in errors.loc[errors["split"] == split, "value"].drop_duplicates():
            y += 1
            rows[split, value] = y
            ticks.append((y, value))
        y += 1.6
    fig = base_figure(680, margin={"l": 175, "r": 15, "t": 30, "b": 50})
    for name, colour, label in (
        (LABELLED, ORANGE, "Labelled lines, 106 clips"),
        (PIPELINE, BLUE, "Full pipeline, 12 clips"),
    ):
        d = errors[(errors["comparison"] == name) & (errors["split"] != "all")]
        fig.add_scatter(
            x=d["mae"].round(3).tolist(),
            y=[rows[key] for key in zip(d["split"], d["value"], strict=True)],
            customdata=d[["value", "n", "clips"]].to_numpy().tolist(), name=label, mode="markers",
            marker={"size": 11, "color": colour, "line": {"color": "white", "width": 2}},
            hovertemplate="<b>%{x:.1f} km/h</b>, %{customdata[0]}<br>%{customdata[1]:,} speeds "
            "from %{customdata[2]} clips<extra>" + name + "</extra>",
        )  # fmt: skip
    for at, text in notes:
        fig.add_annotation(
            x=0, xref="paper", xanchor="left", xshift=-170, y=at, text=f"<b>{text}</b>",
            showarrow=False,
        )  # fmt: skip
    fig.update_xaxes(range=[0, 7.2], title="Mean speed error (km/h)")
    fig.update_yaxes(
        range=[y - 0.6, -0.8], tickvals=[t[0] for t in ticks], ticktext=[t[1] for t in ticks],
        automargin=False,
    )  # fmt: skip
    return fig


def noise_map(study: pd.DataFrame) -> go.Figure:
    """Speed error from calibration noise, by the formula. page.js rescales it with the slider."""
    fig = pitch_figure(400, bottom=55)
    fig.add_trace(
        heat_trace(
            study["x"], study["y"], study["speed_delta_0.9"].round(4), 4,
            "<b>%{z:.2f} km/h</b><extra></extra>",
        ).update(xgap=0, ygap=0)
    )  # fmt: skip
    return fig.add_trace(pitch_lines("#44524a"))


def noise_lines(study: pd.DataFrame) -> go.Figure:
    """Median error against noise: formula as lines, Monte Carlo where it was run (2 px)."""
    fig = base_figure(400, legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"})
    for (rho, label), colour in zip(RHO.items(), (BLUE, ORANGE, AQUA), strict=True):
        slope = study[f"speed_delta_{rho}"].median() / MAP_SIGMA_PX
        fig.add_scatter(
            x=[0, 4], y=[0, round(4 * slope, 4)], mode="lines", name=label,
            line={"color": colour, "width": 2}, hoverinfo="skip",
        )  # fmt: skip
        fig.add_scatter(
            x=[MAP_SIGMA_PX], y=[round(study[f"speed_mc_{rho}"].median(), 4)], mode="markers",
            showlegend=False,
            marker={"size": 11, "color": colour, "line": {"color": "white", "width": 2}},
            hovertemplate="Monte Carlo at 2 px: <b>%{y:.2f} km/h</b><extra>" + label + "</extra>",
        )  # fmt: skip
    fig.add_shape(type="line", x0=2, x1=2, y0=0, y1=1, yref="paper", line={"color": INK, "width": 1,
                  "dash": "dot"})  # fmt: skip
    fig.update_xaxes(range=[0, 4.1], title="Noise on the clicked points (px)")
    fig.update_yaxes(range=[0, 2.2], title="Median speed error (km/h)")
    return fig


def windows(table: pd.DataFrame) -> go.Figure:
    fig = base_figure(360)
    for column, colour, label in (
        ("rmse", BLUE, "total error"),
        ("noise_rmse", ORANGE, "from noise"),
        ("smoothing_rmse", AQUA, "from flattening real bursts"),
    ):
        fig.add_scatter(
            x=table["window_s"].tolist(), y=table[column].round(3).tolist(), name=label,
            mode="lines+markers", line={"color": colour, "width": 2}, marker={"size": 8},
            hovertemplate="%{y:.2f} km/h",
        )  # fmt: skip
    fig.add_vline(x=0.6, line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.add_annotation(x=0.6, y=4.2, text="used here", showarrow=False, xanchor="left", xshift=5,
                       font={"color": MUTED})  # fmt: skip
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Smoothing window (s)", range=[0, 2.5], unifiedhovertitle_text="%{x} s")
    fig.update_yaxes(title="Speed RMSE (km/h)", range=[0, 4.5])
    return fig


def keypoints(table: pd.DataFrame) -> go.Figure:
    labels = ["All 11 points", "6, spread out", "4, spread out", "6 around one box"]
    fig = base_figure(360, margin={"l": 120, "r": 45, "t": 12, "b": 50}, bargap=0.45)
    values = table["speed_kmh"].round(3).tolist()
    fig.add_bar(
        x=values, y=labels, orientation="h", marker={"color": BLUE, "cornerradius": 4},
        text=[f"{v:.2f}" for v in values], textposition="outside", cliponaxis=False,
        customdata=table["position_m"].round(3).tolist(),
        hovertemplate="<b>%{x:.2f} km/h</b> speed error<br>%{customdata:.2f} m position error"
        "<extra></extra>",
    )  # fmt: skip
    fig.update_xaxes(title="Median speed error (km/h)", range=[0, 4])
    fig.update_yaxes(autorange="reversed")
    return fig


def calibration(table: pd.DataFrame) -> go.Figure:
    fig = base_figure(400)
    fig.add_scatter(x=[0, 3.8], y=[0, 3.8], mode="lines", name="ideal", hoverinfo="skip",
                    line={"color": MUTED, "width": 1, "dash": "dash"})  # fmt: skip
    for band, colour, label in (
        ("sigma", BLUE, "fitted band"),
        ("sigma_pixel", ORANGE, "pixel noise only"),
    ):
        d = table[table["band"] == band]
        fig.add_scatter(
            x=d["predicted"].round(3).tolist(), y=d["observed"].round(3).tolist(), name=label,
            mode="lines+markers", line={"color": colour, "width": 2}, marker={"size": 8},
            customdata=d["n"].tolist(),
            hovertemplate="predicted %{x:.1f}, observed <b>%{y:.1f} km/h</b><br>"
            "%{customdata:,} speeds<extra>" + label + "</extra>",
        )  # fmt: skip
    fig.update_xaxes(title="Predicted 1σ (km/h)", range=[0, 3.8])
    fig.update_yaxes(title="Observed 68% error (km/h)", range=[0, 3.8])
    return fig


def coverage(table: pd.DataFrame) -> go.Figure:
    d = table[table["split"] == "shown speed (km/h)"]
    fig = base_figure(400, barmode="group", bargap=0.3, bargroupgap=0.08)
    for column, colour, label in (
        ("sigma_in_1", BLUE, "fitted band"),
        ("sigma_pixel_in_1", ORANGE, "pixel noise only"),
        ("sigma_constant_in_1", AQUA, "same width for all"),
    ):
        values = (100 * d[column]).round(1).tolist()
        fig.add_bar(
            x=[f"{v} km/h" for v in d["value"]], y=values, name=label, customdata=d["n"].tolist(),
            marker={"color": colour, "cornerradius": 4}, text=[f"{v:.0f}" for v in values],
            textposition="outside",
            hovertemplate="<b>%{y:.0f}%</b> inside ±1σ<br>%{customdata:,} speeds<extra>"
            + label + "</extra>",
        )  # fmt: skip
    fig.add_hline(y=68, line={"color": MUTED, "width": 1, "dash": "dash"})
    fig.update_xaxes(title="Speed shown", showgrid=False)
    fig.update_yaxes(title="Errors inside ±1σ (%), ideal 68", range=[0, 100])
    return fig


def clip_pitch() -> go.Figure:
    """Empty pitch. page.js fills the player trace from the clip data."""
    fig = pitch_figure(380)
    fig.add_trace(pitch_lines("rgba(255,255,255,.75)"))
    fig.add_scatter(
        x=[], y=[], text=[], customdata=[], mode="markers+text", textposition="top center",
        textfont={"color": "white", "size": 11}, marker={"size": 12},
        hovertemplate="%{customdata}<extra></extra>", showlegend=False,
    )  # fmt: skip
    return fig.update_layout(plot_bgcolor="#2f6d33")


def clip_player() -> go.Figure:
    """Empty speed chart of one player: band, trusted speed, grey speed. Filled by page.js."""
    fig = base_figure(380)
    fig.add_scatter(x=[], y=[], fill="toself", fillcolor="rgba(37,125,224,.2)", mode="lines",
                    line={"width": 0}, name="±1σ band", hoverinfo="skip")  # fmt: skip
    for name, colour in (("speed", BLUE), ("grey: do not trust", "#8a938d")):
        fig.add_scatter(x=[], y=[], customdata=[], mode="lines", name=name, connectgaps=False,
                        line={"color": colour, "width": 3},
                        hovertemplate="%{x:.1f} s: <b>%{customdata}</b><extra></extra>",
                        )  # fmt: skip
    fig.add_shape(type="line", x0=0, x1=0, y0=0, y1=1, yref="paper",
                  line={"color": INK, "width": 1})  # fmt: skip
    fig.update_xaxes(title="Time in the clip (s)", range=[0, 10])
    fig.update_yaxes(title="Speed (km/h)", range=[0, 40])
    return fig
