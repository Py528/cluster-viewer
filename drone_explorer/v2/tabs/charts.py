"""Charts tab: category bars, cluster×size heatmap, bridge objects.

Depends on: constants, analysis, thumbs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .. import analysis, thumbs
from ..config import cfg


def render(shown: pd.DataFrame, df_all: pd.DataFrame, emb: np.ndarray) -> None:
    if len(shown) == 0:
        st.info("No objects match the current filters — nothing to chart.")
        return

    col_a, col_b = st.columns(2)
    col_c, col_d = st.columns(2)
    for holder, col_name in ((col_a, "size"), (col_b, "color"),
                             (col_c, "position"), (col_d, "drone_type")):
        counts = shown[col_name].value_counts().reset_index()
        counts.columns = [col_name, "count"]
        holder.plotly_chart(
            px.bar(counts, x=col_name, y="count", color_discrete_sequence=["#117733"]),
            use_container_width=True,
        )

    st.subheader("Cluster × size")
    heat = shown[shown["cluster"] != -1].pivot_table(
        index="cluster", columns="size", values="id", aggfunc="count", fill_value=0)
    if heat.empty:
        st.caption("No clustered objects in the current view.")
    else:
        hfig = go.Figure(go.Heatmap(
            z=heat.values, x=list(heat.columns), y=[str(v) for v in heat.index],
            colorscale="Greens", colorbar=dict(title="count")))
        hfig.update_layout(height=380, template="plotly_white",
                           margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(hfig, use_container_width=True)

    with st.expander(f"Bridge objects ({len(shown)} shown — computed on all objects)"):
        ch = cfg().charts
        if len(df_all) > ch.bridge_limit:
            st.caption(f"Bridge computation skipped above {ch.bridge_limit:,} objects.")
            return
        bridges = analysis.bridge_ids(emb, tuple(df_all["cluster"].to_numpy()),
                                      k=cfg().analysis.knn_k)
        in_view = [b for b in bridges if b in set(shown["id"].tolist())]
        st.caption(f"{len(bridges)} bridges overall, {len(in_view)} in the current "
                   "view. These objects sit between two or more clusters in "
                   "embedding space.")
        if in_view[:24]:
            bsrc = df_all[df_all["id"].isin(in_view[:24])].reset_index(drop=True)
            n_cols = cfg().gallery.cols
            for row_start in range(0, len(bsrc), n_cols):
                cols = st.columns(n_cols)
                for j, col in enumerate(cols):
                    row = bsrc.iloc[row_start + j] if row_start + j < len(bsrc) else None
                    with col:
                        if row is None:
                            continue
                        col.image(thumbs.get_thumb(row, "masked"),
                                  use_container_width=True)
                        col.caption(f"id {int(row['id'])} | cluster {int(row['cluster'])}")