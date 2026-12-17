"""Build the map figure. Pure function: dataframe in, plotly figure out.

Depends on: constants (palette only) + plotly/numpy.
"""
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from .config import cfg


def _ring_trace(cx: float, cy: float, r: float, color: str, width: float,
                **style) -> go.Scatter:
    theta = np.linspace(0.0, 2.0 * np.pi, 121)
    return go.Scatter(
        x=cx + r * np.cos(theta), y=cy + r * np.sin(theta), mode="lines",
        line=dict(color=color, width=width, dash="dot"),
        hoverinfo="skip", showlegend=False, **style)


def build_map_figure(map_df, color_by: str, *,
                     x_range=None, y_range=None,
                     anchor_ring=None, highlight_ids=None,
                     marker_size=None, height=None) -> go.Figure:
    """map_df must have x, y, id, drone_type, cluster columns and `color_by`.

    anchor_ring: (cx, cy, r) or None. highlight_ids: iterable of object ids to
    emphasise with an open-ring overlay (no customdata -> selection unaffected).
    x_range/y_range: explicit axis ranges (zoom), None = autoscale.
    marker_size/height: None -> values from super_config.json (map section).
    """
    m = cfg().map
    palette = cfg().appearance.palette
    marker_size = m.marker_size if marker_size is None else marker_size
    height = m.height if height is None else height

    df = map_df.copy()
    # Plotly gotcha: dataset has a column literally named `color`, which
    # collides with plotly's `color=` argument — hence the temp column.
    df["map_color"] = df[color_by].astype(str)
    unique_vals = sorted(df["map_color"].unique(),
                         key=lambda v: (v == "-1", v))  # outliers (-1) last
    cmap = {v: palette[i % len(palette)] for i, v in enumerate(unique_vals)}

    fig = px.scatter(
        df, x="x", y="y", color="map_color",
        color_discrete_map=cmap, category_orders={"map_color": unique_vals},
        custom_data=["id", "drone_type", "cluster"],
        labels={"x": "", "y": "", "map_color": color_by},
    )
    fig.update_traces(
        marker=dict(size=marker_size, opacity=0.85),
        hovertemplate=("id %{customdata[0]} | %{customdata[1]}"
                       "<br>cluster %{customdata[2]}<extra></extra>"))
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(itemsizing="constant", orientation="h",
                    yanchor="bottom", y=1.0, x=0),
        template="plotly_white")

    # Explicit zoom ranges (plotly 7: update_xaxes/update_yaxes, plural).
    if x_range is not None:
        fig.update_xaxes(range=[x_range[0], x_range[1]])
    if y_range is not None:
        fig.update_yaxes(range=[y_range[0], y_range[1]])

    # Highlight overlay for cluster-member points: open rings around each
    # member (no customdata, so lasso/box selection is unaffected). Drawn after
    # update_traces so scatter marker styling is untouched.
    if highlight_ids:
        hl = map_df[map_df["id"].isin(set(highlight_ids))]
        if len(hl):
            # Two concentric outlines (dark outer + light inner) so the ring is
            # legible on both light and dark plot backgrounds — a single dark
            # ring vanishes under a dark Streamlit theme, a light one on white.
            fig.add_trace(go.Scatter(
                x=hl["x"], y=hl["y"], mode="markers",
                marker=dict(size=marker_size + 7, color="rgba(0,0,0,0)",
                            line=dict(color=m.highlight_color, width=3)),
                hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=hl["x"], y=hl["y"], mode="markers",
                marker=dict(size=marker_size + 5, color="rgba(0,0,0,0)",
                            line=dict(color="#ffffff", width=1.5)),
                hoverinfo="skip", showlegend=False))
    if anchor_ring is not None:
        cx, cy, r = anchor_ring
        fig.add_trace(_ring_trace(cx, cy, r, m.anchor_ring_color, 1.5))
        fig.add_trace(go.Scatter(
            x=[cx], y=[cy], mode="markers",
            marker=dict(size=8, color=m.anchor_centroid_color, symbol="x"),
            hovertemplate="radius centroid<extra></extra>", showlegend=False))
    return fig