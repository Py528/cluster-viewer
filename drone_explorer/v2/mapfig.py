"""Build the map figure. Pure function: dataframe in, plotly figure out.

Depends on: constants (palette only) + plotly.
"""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from .config import cfg




def build_map_figure(map_df, color_by: str, *,
                     x_range=None, y_range=None,
                     centroid=None, radius=None,
                     marker_size=None, height=None) -> go.Figure:
    """map_df must have x, y, id, drone_type, cluster columns and `color_by`.

    centroid: (cx, cy) in map space; with `radius` draws a single circle shape
    (the radius boundary) plus an × centroid marker, and forces equal aspect
    (scaleanchor) so the circle renders round. x_range/y_range: explicit axis
    ranges (zoom), None = autoscale. marker_size/height: None -> super_config.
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

    # Radius tool overlay: one circle (radius boundary) around the cluster
    # centroid + an × marker at the centroid. Equal aspect (scaleanchor) keeps
    # the circle round instead of an oval.
    if centroid is not None and radius:
        cx, cy = centroid
        fig.add_shape(type="circle", x0=cx - radius, y0=cy - radius,
                      x1=cx + radius, y1=cy + radius,
                      line=dict(color=m.circle_color, width=2),
                      fillcolor="rgba(0,0,0,0)")
        fig.add_trace(go.Scatter(
            x=[cx], y=[cy], mode="markers",
            marker=dict(size=10, color=m.centroid_color, symbol="x"),
            hovertemplate="cluster centroid<extra></extra>", showlegend=False))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig