"""Zoom controls: three buttons owning the map_view state.

Pure math lives in geometry; this module only wires widgets -> state.
Depends on: constants, geometry, state.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import geometry, state
from .config import cfg


def render(df_all: pd.DataFrame) -> None:
    """Draw the zoom in/out/reset buttons; each updates map_view and reruns."""
    m = cfg().map
    zoom_factor = m.zoom_factor
    (fx0, fx1), (fy0, fy1) = geometry.full_extent(
        df_all["x"], df_all["y"], m.extent_pad_frac)
    view = state.get_view()
    cur_x = view["x"] if view["x"] is not None else (fx0, fx1)
    cur_y = view["y"] if view["y"] is not None else (fy0, fy1)

    z_in, z_out, z_reset, _spacer = st.columns([1, 1, 1, 5])
    if z_in.button("Zoom in", width="stretch", help="Zoom in around the view centre"):
        state.set_view(*geometry.zoom_step(cur_x, cur_y, zoom_factor))
        st.rerun()
    if z_out.button("Zoom out", width="stretch", help="Zoom out around the view centre"):
        state.set_view(*geometry.zoom_step(cur_x, cur_y, 1.0 / zoom_factor))
        st.rerun()
    if z_reset.button("Reset view", width="stretch",
                      help="Back to autoscale over all objects"):
        state.set_view(None, None)
        st.rerun()
    st.caption("Zoom with the buttons or the scroll wheel · Reset view restores "
               "the full extent.")