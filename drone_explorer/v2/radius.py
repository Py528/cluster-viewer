"""Radius tool sidebar component: optionally draw a circle around cluster
centroid(s) and keep/remove points by 2D distance to the centroid.

Scope is either a single cluster (incl. -1 outliers) or ALL clusters at once
(each point compared to its own cluster's centroid). The whole feature is
default OFF so nothing is drawn/filtered until the user enables it.

Depends on: config, numpy, pandas, streamlit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from .config import cfg


@dataclass
class RadiusResult:
    """Outcome of one radius-tool pass: the (possibly filtered) table, the
    circles to draw, and the inside/outside counts."""
    shown: pd.DataFrame
    circles: list = field(default_factory=list)  # [(cx, cy, r), ...] to draw
    radius: float | None = None
    inside_count: int = 0
    outside_count: int = 0


def _centroid(df_all: pd.DataFrame, g: int) -> tuple | None:
    """Mean (x, y) of cluster g's points, or None when the cluster is empty."""
    pts = df_all[df_all["cluster"] == g]
    if pts.empty:
        return None
    return (float(pts["x"].mean()), float(pts["y"].mean()))


def render(df_all: pd.DataFrame, shown: pd.DataFrame) -> RadiusResult:
    """Draw the radius sidebar and compute circles/counts/filter. Default off
    -> shown passes through untouched."""
    with st.sidebar.expander("Radius tool", expanded=True):
        r_cfg = cfg().radius
        enabled = st.toggle("Enable cluster circle", value=False)
        scope = st.selectbox("Scope", ["single cluster", "all clusters"])
        radius = st.slider("Radius (map units)", 0.1, float(r_cfg.radius_max),
                           float(r_cfg.radius_default), 0.05)
        apply_filter = st.toggle("Apply radius filter", value=False)
        mode = st.radio("Mode", ["keep inside", "remove inside"], horizontal=True,
                        label_visibility="collapsed")

        result = RadiusResult(shown=shown, radius=radius)
        if not enabled:
            return result

        cluster_numbers = sorted(df_all["cluster"].unique())  # includes -1
        if scope == "single cluster":
            groups = [st.selectbox("Cluster", cluster_numbers, index=0)]
        else:
            groups = list(cluster_numbers)

        cent_of = {g: _centroid(df_all, g) for g in groups}
        cent_of = {g: c for g, c in cent_of.items() if c is not None}
        # (cx, cy, r, cluster) so the map can tag each centroid × for clicks.
        result.circles = [(*c, radius, g) for g, c in cent_of.items()]
        if not cent_of:
            st.info("No points for the selected cluster(s).")
            return result

        # inside = 2D distance from each shown point to the relevant centroid
        if scope == "single cluster":
            cx, cy = next(iter(cent_of.values()))
            dist = np.hypot(shown["x"].to_numpy() - cx, shown["y"].to_numpy() - cy)
            inside = dist <= radius
        else:  # all clusters: each point vs its own cluster centroid
            cx = shown["cluster"].map({g: c[0] for g, c in cent_of.items()})
            cy = shown["cluster"].map({g: c[1] for g, c in cent_of.items()})
            dist = np.hypot(shown["x"] - cx, shown["y"] - cy)
            inside = (dist <= radius).fillna(False).to_numpy()

        result.inside_count = int(inside.sum())
        result.outside_count = int(len(shown) - result.inside_count)
        st.caption(f"**{result.inside_count}** inside · "
                   f"**{result.outside_count}** outside (r = {radius:.2f})")

        if apply_filter:
            if mode == "keep inside":
                result.shown = shown[inside]
            else:
                result.shown = shown[~inside]
    return result


def render_ring_captions(result: RadiusResult) -> None:
    """Circle legend line for the main area (after the map chart)."""
    if result.circles:
        st.caption(f"× marks each cluster centroid; the circle(s) (r = "
                   f"{result.radius:.2f} map units) split inside "
                   f"({result.inside_count:,}) vs outside "
                   f"({result.outside_count:,}) by 2D distance.")
