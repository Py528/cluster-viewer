"""Build the map figure. Pure function: dataframe in, plotly figure out.

Depends on: constants (palette only) + plotly.
"""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from .config import cfg




def palette_map(map_df, color_by: str) -> tuple[list, dict]:
    """(ordered unique categories, {category: hex color}); outliers (-1) last.
    Shared by the 2D/3D figures and the lasso3d component so every view of the
    same data gets identical colors."""
    palette = cfg().appearance.palette
    unique_vals = sorted(map_df[color_by].astype(str).unique(),
                         key=lambda v: (v == "-1", v))
    cmap = {v: palette[i % len(palette)] for i, v in enumerate(unique_vals)}
    return unique_vals, cmap


def build_map_figure(map_df, color_by: str, *,
                     x_range=None, y_range=None,
                     circles=None,
                     marker_size=None, height=None) -> go.Figure:
    """map_df must have x, y, id, drone_type, cluster columns and `color_by`.

    circles: list of (cx, cy, r); for each draws a circle shape (radius
    boundary) + an × centroid marker, and forces equal aspect (scaleanchor) so
    circles render round. x_range/y_range: explicit axis ranges (zoom), None =
    autoscale. marker_size/height: None -> super_config.
    """
    m = cfg().map
    marker_size = m.marker_size if marker_size is None else marker_size
    height = m.height if height is None else height

    df = map_df.copy()
    # Plotly gotcha: dataset has a column literally named `color`, which
    # collides with plotly's `color=` argument — hence the temp column.
    df["map_color"] = df[color_by].astype(str)
    unique_vals, cmap = palette_map(df, "map_color")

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

    # Radius tool overlay: a circle (radius boundary) + × centroid marker per
    # circle spec. Equal aspect (scaleanchor) keeps circles round.
    if circles:
        for cx, cy, r, c in circles:
            fig.add_shape(type="circle", x0=cx - r, y0=cy - r,
                          x1=cx + r, y1=cy + r,
                          line=dict(color=m.circle_color, width=2),
                          fillcolor="rgba(0,0,0,0)")
            # customdata marks this as a centroid click carrying its cluster id,
            # so the app can select the whole cluster on click.
            fig.add_trace(go.Scatter(
                x=[cx], y=[cy], mode="markers",
                marker=dict(size=16, color=m.centroid_color, symbol="x"),
                customdata=[[c, "centroid"]],
                hovertemplate=f"cluster {c} centroid<extra></extra>",
                showlegend=False))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def build_map_figure_3d(map_df, color_by: str, *,
                        marker_size=None, height=None) -> go.Figure:
    """3D map (FiftyOne-style): map_df carries x3/y3/z3 (PCA coords); one
    Scatter3d per color category, same palette/customdata/legend as the 2D map.
    Interaction is the plotly 3D orbit camera; selection uses customdata."""
    m = cfg().map
    marker_size = m.marker_size if marker_size is None else marker_size
    height = m.height if height is None else height

    df = map_df.copy()
    df["map_color"] = df[color_by].astype(str)
    unique_vals, cmap = palette_map(df, "map_color")

    fig = px.scatter_3d(
        df, x="x3", y="y3", z="z3", color="map_color",
        color_discrete_map=cmap, category_orders={"map_color": unique_vals},
        custom_data=["id", "drone_type", "cluster"],
        labels={"x3": "", "y3": "", "z3": "", "map_color": color_by},
    )
    fig.update_traces(
        marker=dict(size=marker_size, opacity=0.85),
        hovertemplate=("id %{customdata[0]} | %{customdata[1]}"
                       "<br>cluster %{customdata[2]}<extra></extra>"))
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(itemsizing="constant", orientation="h",
                    yanchor="bottom", y=1.0, x=0),
        template="plotly_white",
        scene=dict(xaxis=dict(visible=True), yaxis=dict(visible=True),
                   zaxis=dict(visible=True)))
    return fig