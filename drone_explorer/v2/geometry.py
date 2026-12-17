"""Pure geometry: rings, extents, zoom steps. No streamlit, no I/O.

Every function takes plain arrays/tuples and returns plain values, so each
is unit-testable in isolation. Depends on: numpy only.
"""
from __future__ import annotations

import numpy as np


def bounding_circle(xs, ys) -> tuple[float, float, float] | None:
    """(cx, cy, r): centroid + max distance to it. None if degenerate."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) == 0:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    r = float(np.hypot(xs - cx, ys - cy).max())
    if r <= 1e-9:
        return None
    return cx, cy, r


def cluster_ring_specs(df_clustered) -> tuple[list, list]:
    """One bounding circle per cluster (df_clustered excludes outliers).

    Returns ([(cx, cy, r), ...], [(cx, cy), ...])."""
    rings, centers = [], []
    for _, grp in df_clustered.groupby("cluster"):
        spec = bounding_circle(grp["x"], grp["y"])
        if spec is None:
            continue
        cx, cy, r = spec
        centers.append((cx, cy))
        rings.append(spec)
    return rings, centers


def anchor_ring_spec(df, anchor_ids, inside_mask) -> tuple[float, float, float] | None:
    """Ring around the anchor centroid enclosing every inside object."""
    anchor_xy = df.loc[df["id"].isin(anchor_ids), ["x", "y"]]
    if anchor_xy.empty:
        return None
    cx, cy = float(anchor_xy["x"].mean()), float(anchor_xy["y"].mean())
    inside_xy = df[inside_mask][["x", "y"]]
    if inside_xy.empty:
        return None
    r = float(np.hypot(inside_xy["x"].to_numpy() - cx,
                       inside_xy["y"].to_numpy() - cy).max())
    return (cx, cy, r) if r > 1e-9 else None


def full_extent(xs, ys, pad_frac: float) -> tuple[tuple, tuple]:
    """Padded (x, y) extent over the given coordinates — the reset baseline."""
    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
    px, py = (x1 - x0) * pad_frac + 1e-9, (y1 - y0) * pad_frac + 1e-9
    return (x0 - px, x1 + px), (y0 - py, y1 + py)


def zoom_step(cur_x: tuple, cur_y: tuple, factor: float) -> tuple[tuple, tuple]:
    """Multiply both half-extents by `factor` around their common centre.
    factor < 1 zooms in, factor > 1 zooms out."""
    assert factor > 0.0
    ccx = (cur_x[0] + cur_x[1]) / 2.0
    ccy = (cur_y[0] + cur_y[1]) / 2.0
    hx = (cur_x[1] - cur_x[0]) / 2.0 * factor
    hy = (cur_y[1] - cur_y[0]) / 2.0 * factor
    return (ccx - hx, ccx + hx), (ccy - hy, ccy + hy)