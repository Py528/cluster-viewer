"""Gallery tab: thumbnails of the selection (or everything shown), paged.

Depends on: config, thumbs, state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import state, thumbs
from ..config import cfg
from ..constants import GALLERY_MODES


def _similarity_caption(row: pd.Series, sims: np.ndarray | None) -> str:
    if sims is None:
        return "sim —"
    return f"sim {float(sims[int(row['id'])]):.3f}"


def _thumb_grid(src: pd.DataFrame, page: int, n_pages: int, mode: str,
                sims: np.ndarray | None) -> None:
    g = cfg().gallery
    per_page, n_cols = g.per_page, g.cols
    start = page * per_page
    chunk = src.iloc[start:start + per_page]
    for row_start in range(0, len(chunk), n_cols):
        cols = st.columns(n_cols)
        for j, col in enumerate(cols):
            row = chunk.iloc[row_start + j] if row_start + j < len(chunk) else None
            with col:
                if row is None:
                    st.empty()
                    continue
                col.image(thumbs.get_thumb(row, mode), use_container_width=True)
                col.caption(f"{int(row['id'])} | {row['drone_type']} | "
                            f"cluster {int(row['cluster'])} | "
                            f"{_similarity_caption(row, sims)}")
    prev_c, mid_c, next_c = st.columns([1, 2, 1])
    if prev_c.button("Prev", disabled=page == 0, use_container_width=True):
        state.set_page(page - 1)
        st.rerun()
    mid_c.caption(f"Page {page + 1} / {max(n_pages, 1)} — showing "
                  f"{len(chunk)} of {len(src)} objects")
    if next_c.button("Next", disabled=page >= n_pages - 1, use_container_width=True):
        state.set_page(page + 1)
        st.rerun()


def render(shown: pd.DataFrame, sims: np.ndarray | None,
           selected_ids: list) -> None:
    sel_count = len(selected_ids)
    source = shown[shown["id"].isin(selected_ids)] if sel_count else shown
    if len(source) == 0:
        st.info("Nothing to show. Adjust the filters or select objects on the map.")
        return
    if sel_count:
        st.caption(f"Gallery shows the **{sel_count} selected** objects. "
                   "Clear the selection to see all shown objects.")
    else:
        st.caption("No selection — showing all objects that pass the filters.")

    # Inspector: pick an object -> full image with its COCO mask outline.
    ids = source["id"].tolist()
    default_idx = 0
    if sel_count and selected_ids[0] in ids:
        default_idx = ids.index(selected_ids[0])
    insp_id = st.selectbox("Inspect object (full image + mask outline)", ids,
                           index=default_idx, format_func=lambda v: f"id {v}")
    insp_row = source[source["id"] == insp_id].iloc[0]
    st.image(thumbs.get_thumb(insp_row, "full_mask"), use_container_width=True)

    crop_mode = st.radio("Crop view", list(GALLERY_MODES), horizontal=True)
    mode = GALLERY_MODES[crop_mode]
    n_pages = (len(source) + cfg().gallery.per_page - 1) // cfg().gallery.per_page
    page = min(state.get_page(), max(n_pages - 1, 0))
    _thumb_grid(source, page, n_pages, mode, sims)