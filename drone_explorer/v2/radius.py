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
    highlight_ids: list = field(default_factory=list)  # member points to emphasise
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
        # Rings around cluster centroids were misleading (the radius lives in
        # embedding space, a 2D circle misrepresents it). Instead, let the user
        # emphasise member points of chosen clusters on the map.
        highlight_clusters = st.multiselect(
            "Highlight cluster members", cluster_numbers,
            help="Emphasise the member points of these clusters on the map")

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

        if highlight_clusters:
            result.highlight_ids = df_all.loc[
                df_all["cluster"].isin(highlight_clusters), "id"].tolist()
    return result


def render_ring_captions(result: RadiusResult) -> None:
    """Ring/highlight legend lines for the main area (after the map chart)."""
    if result.highlight_ids:
        st.caption(f"Open rings highlight the member points of the selected "
                   f"cluster(s) ({len(result.highlight_ids):,} objects).")
    if result.ring_spec is not None:
        st.caption(f"Dotted ring: circle around the anchor centroid enclosing "
                   f"all {result.inside_count} objects inside the radius "
                   f"(r = {result.ring_spec[2]:.2f} map units). 2D distance "
                   "only approximates embedding similarity.")