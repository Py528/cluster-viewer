"""Radius tool sidebar component: anchor + threshold keep/remove, plus the
ring geometry the map draws.

Depends on: constants, geometry, analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from . import analysis, geometry
from .config import cfg


@dataclass
class RadiusResult:
    shown: pd.DataFrame
    sims: np.ndarray | None = None      # similarity vector, None = tool off
    ring_spec: tuple | None = None      # (cx, cy, r) anchor ring
    all_ring_spec: tuple | None = None  # ([(cx, cy, r)], [(cx, cy)])
    inside_count: int = 0


def render(df_all: pd.DataFrame, emb: np.ndarray, shown: pd.DataFrame,
           selected_ids: list) -> RadiusResult:
    with st.sidebar.expander("Radius tool", expanded=True):
        r = cfg().radius
        cluster_numbers = sorted([c for c in df_all["cluster"].unique() if c != -1])
        anchor_mode = st.selectbox("Anchor", ["none", "current selection"] +
                                   [f"cluster {c}" for c in cluster_numbers])
        threshold = st.slider("Similarity threshold", 0.0, 1.0,
                              r.threshold_default, 0.01)
        # Mode is functional (the keep/remove branch keys off these exact
        # strings), so it stays hardcoded — not a config knob.
        mode = st.radio("Mode", ["keep inside", "remove inside"], horizontal=True,
                        label_visibility="collapsed")
        show_all_rings = st.checkbox(
            "All-cluster rings", value=r.all_rings_default,
            help="Faint dotted ring around every cluster centroid, all at once")

        result = RadiusResult(shown=shown)

        anchor_ids: tuple[int, ...] = ()
        if anchor_mode == "current selection":
            anchor_ids = tuple(selected_ids)
        elif anchor_mode.startswith("cluster "):
            c = int(anchor_mode.split()[-1])
            anchor_ids = tuple(df_all.loc[df_all["cluster"] == c, "id"].tolist())

        radius_skip = anchor_mode == "current selection" and not anchor_ids
        if anchor_mode != "none" and not radius_skip:
            sims = analysis.similarity_to(emb, anchor_ids)
            inside_mask = sims >= threshold
            result.sims = sims
            result.inside_count = int(inside_mask.sum())
            st.caption(f"**{result.inside_count}** objects are inside the radius")
            if mode == "keep inside":
                result.shown = shown[inside_mask[shown["id"].to_numpy()]]
            else:
                result.shown = shown[~inside_mask[shown["id"].to_numpy()]]
            if result.inside_count > 0:
                spec = geometry.anchor_ring_spec(df_all, anchor_ids, inside_mask)
                result.ring_spec = spec
        elif radius_skip:
            st.info("Select objects on the map first to use them "
                    "as the radius anchor.")

        if show_all_rings:
            clustered = df_all[df_all["cluster"] != -1]
            rings, centers = geometry.cluster_ring_specs(clustered)
            result.all_ring_spec = (rings, centers)
    return result


def render_ring_captions(result: RadiusResult) -> None:
    """Ring legend lines for the main area (rendered after the map chart)."""
    if result.all_ring_spec and result.all_ring_spec[0]:
        st.caption("Dotted rings around each cluster: bounding circle of its "
                   "members, centered on the cluster centroid (2D map only).")
    if result.ring_spec is not None:
        st.caption(f"Dotted ring: circle around the anchor centroid enclosing "
                   f"all {result.inside_count} objects inside the radius "
                   f"(r = {result.ring_spec[2]:.2f} map units). 2D distance "
                   "only approximates embedding similarity.")