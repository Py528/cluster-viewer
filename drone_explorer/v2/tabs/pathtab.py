"""Path tab: shortest k-NN-graph path between two cluster anchors.

Depends on: constants, analysis, thumbs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import analysis, thumbs
from ..config import cfg


def render(df_all: pd.DataFrame, emb: np.ndarray, cluster_numbers: list) -> None:
    """Pick two clusters and draw their shortest k-NN path as thumbnails."""
    if len(cluster_numbers) < 2:
        st.info("Need at least two clusters to build a path.")
        return

    pcol1, pcol2 = st.columns(2)
    start_cluster = pcol1.selectbox("Cluster A", cluster_numbers, index=0)
    end_cluster = pcol2.selectbox("Cluster B", cluster_numbers,
                                  index=min(1, len(cluster_numbers) - 1))
    if start_cluster == end_cluster:
        st.info("Pick two different clusters.")
        return

    start_members = tuple(df_all.loc[df_all["cluster"] == start_cluster, "id"].tolist())
    end_members = tuple(df_all.loc[df_all["cluster"] == end_cluster, "id"].tolist())
    start_id = analysis.cluster_anchor(emb, start_members)
    end_id = analysis.cluster_anchor(emb, end_members)
    path = analysis.path_between(emb, start_id, end_id, k=cfg().analysis.knn_k)
    if not path:
        st.warning("No path found between these clusters in the embedding graph.")
        return

    psrc = df_all[df_all["id"].isin(path)].set_index("id").loc[path].reset_index()
    st.caption(f"Path of {len(path)} objects from cluster {start_cluster} "
               f"to cluster {end_cluster}.")
    n_cols = cfg().gallery.cols
    for row_start in range(0, len(psrc), n_cols):
        cols = st.columns(n_cols)
        for j, col in enumerate(cols):
            row = psrc.iloc[row_start + j] if row_start + j < len(psrc) else None
            with col:
                if row is None:
                    continue
                col.image(thumbs.get_thumb(row, "context"), use_container_width=True)
                arrow = " → " if row_start + j < len(psrc) - 1 else ""
                col.caption(f"id {int(row['id'])} | cluster {int(row['cluster'])}{arrow}")