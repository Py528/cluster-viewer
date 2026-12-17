"""Radius tool sidebar component: pick a cluster, mark its 2D centroid, draw a
single circle of radius r, and keep/remove points by 2D distance to the
centroid. Pure geometry in MAP space (x/y), not embedding space.

Depends on: constants, config, numpy, pandas, streamlit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from .config import cfg


@dataclass
class RadiusResult:
    shown: pd.DataFrame
    centroid: tuple | None = None   # (cx, cy) of selected cluster, map space
    radius: float | None = None     # circle radius in map units
    inside_count: int = 0
    outside_count: int = 0


def render(df_all: pd.DataFrame, shown: pd.DataFrame) -> RadiusResult:
    with st.sidebar.expander("Radius tool", expanded=True):
        r_cfg = cfg().radius
        cluster_numbers = sorted([c for c in df_all["cluster"].unique() if c != -1])
        cluster = st.selectbox("Cluster", cluster_numbers, index=0)
        radius = st.slider("Radius (map units)", 0.1, float(r_cfg.radius_max),
                           float(r_cfg.radius_default), 0.05)
        apply_filter = st.toggle("Apply radius filter", value=False)
        mode = st.radio("Mode", ["keep inside", "remove inside"], horizontal=True,
                        label_visibility="collapsed")

        result = RadiusResult(shown=shown, radius=radius)

        pts = df_all[df_all["cluster"] == cluster]
        if pts.empty:
            st.info("No points in this cluster.")
            return result
        cx, cy = float(pts["x"].mean()), float(pts["y"].mean())
        result.centroid = (cx, cy)

        dist = np.hypot(shown["x"].to_numpy() - cx, shown["y"].to_numpy() - cy)
        inside = dist <= radius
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
    """Circle/centroid legend line for the main area (after the map chart)."""
    if result.centroid is not None:
        st.caption(f"× marks the cluster centroid; the circle (r = "
                   f"{result.radius:.2f} map units) splits inside "
                   f"({result.inside_count:,}) vs outside "
                   f"({result.outside_count:,}) by 2D distance.")
