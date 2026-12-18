"""Auto-spread layout: shift each cluster's points so its centroid is packed
apart from the others (circle-packing), keeping each cluster's internal shape.

Pure packing lives in `spread()`; `render()` draws the sidebar toggle.
Depends on: constants-free (numpy/pandas), streamlit only in render.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def _stats(df: pd.DataFrame) -> list:
    """[cluster, cx, cy, r] per group; r = 90th-percentile point distance."""
    out = []
    for g, sub in df.groupby("cluster"):
        cx, cy = float(sub["x"].mean()), float(sub["y"].mean())
        d = np.hypot(sub["x"].to_numpy() - cx, sub["y"].to_numpy() - cy)
        r = float(np.percentile(d, 90)) if len(d) > 1 else 1e-6
        out.append([g, cx, cy, max(r, 1e-6)])
    return out


def spread(df: pd.DataFrame, gap: float = 0.3) -> pd.DataFrame:
    """Return df with x/y translated per cluster so circles (cx,cy,r) don't
    overlap. Deterministic: largest clusters packed first on expanding rings."""
    stats = sorted(_stats(df), key=lambda t: -t[3])
    placed: list = []
    target = {}
    for g, cx, cy, r in stats:
        if not placed:
            tx, ty = 0.0, 0.0
        else:
            tx, ty = None, None
            for R in np.arange(0.5, 60.0, 0.5):
                for ang in np.arange(0.0, 2 * np.pi, 2 * np.pi / 24):
                    x, y = R * np.cos(ang), R * np.sin(ang)
                    if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + gap) ** 2
                           for px, py, pr in placed):
                        tx, ty = float(x), float(y)
                        break
                if tx is not None:
                    break
        placed.append((tx, ty, r))
        target[g] = (tx, ty)
    out = df.copy()
    for g, (tx, ty) in target.items():
        cx, cy = next((c[1], c[2]) for c in _stats(df) if c[0] == g)
        m = out["cluster"] == g
        out.loc[m, "x"] = out.loc[m, "x"] + (tx - cx)
        out.loc[m, "y"] = out.loc[m, "y"] + (ty - cy)
    return out


def render(df_all: pd.DataFrame) -> pd.DataFrame:
    """Sidebar toggle; returns df_all spread apart when on, else unchanged."""
    on = st.sidebar.toggle(
        "Spread clusters", value=False,
        help="Pack the clusters apart so they stop overlapping (each cluster "
             "keeps its internal shape). Off = the original UMAP layout.")
    return spread(df_all) if on else df_all
