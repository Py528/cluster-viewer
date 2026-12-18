"""Embedding-space analysis (spec §2 semantics). Pure + cached.

Depends on: constants (KNN_K).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors

from .constants import KNN_K


@st.cache_data(show_spinner=False)
def similarity_to(_emb: np.ndarray, anchor_ids: tuple[int, ...]) -> np.ndarray:
    """Cosine similarity of every object to the mean+normalized anchor vector."""
    vec = _emb[list(anchor_ids)].mean(axis=0)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return np.zeros(len(_emb), dtype=np.float32)
    vec = vec / norm
    return (_emb @ vec).astype(np.float32)


@st.cache_data(show_spinner=False)
def bridge_ids(_emb: np.ndarray, _clusters: tuple[int, ...], k: int = KNN_K) -> list[int]:
    """Spec semantics: k-NN neighborhood spans >= 2 clusters, ignoring -1.
    The object's own cluster counts toward the >= 2 test."""
    emb = _emb
    clusters = np.asarray(_clusters)
    n = len(emb)
    if n == 0:
        return []
    k = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(emb)
    _, idx = nn.kneighbors(emb)
    out = []
    for i, row in enumerate(idx):
        seen = {int(clusters[j]) for j in row if clusters[j] != -1}
        if len(seen) >= 2:
            out.append(i)
    return out


def path_between(emb: np.ndarray, start: int, end: int, k: int = KNN_K) -> list[int]:
    """k-NN graph (cosine distance) + Dijkstra; [] if unreachable."""
    n = len(emb)
    if n == 0 or start == end:
        return []
    k = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(emb)
    dist, idx = nn.kneighbors(emb)
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    graph = csr_matrix((dist.ravel(), (rows, cols)), shape=(n, n))
    graph = graph.maximum(graph.T)  # symmetrize
    d, pred = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    if not np.isfinite(d[end]):
        return []
    path = [end]
    while path[-1] != start:
        prev = pred[path[-1]]
        if prev < 0:
            return []
        path.append(int(prev))
    return path[::-1]


@st.cache_data(show_spinner=False)
def cluster_anchor(_emb: np.ndarray, cluster_members: tuple[int, ...]) -> int:
    """Object IN THE CLUSTER most similar to the mean vector of the cluster."""
    members = np.asarray(cluster_members)
    sims = similarity_to(_emb, cluster_members)
    return int(members[np.argmax(sims[members])])