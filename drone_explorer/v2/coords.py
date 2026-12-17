"""3D embedding projection: PCA to 3 components via SVD (as in FiftyOne's
embeddings_3d). Pure + cached; returns (n, 3) float32 coords.

Depends on: numpy, streamlit (cache only).
"""
from __future__ import annotations

import numpy as np
import streamlit as st


@st.cache_data(show_spinner=False)
def pca3(_emb: np.ndarray) -> np.ndarray:
    """(n, 3) PCA coordinates (PC1..PC3) of the embeddings."""
    X = np.asarray(_emb, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return (U[:, :3] * S[:3]).astype(np.float32)
