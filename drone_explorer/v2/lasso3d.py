"""Streamlit wrapper for the v2/components/lasso3d custom component.

The component renders the 3D embedding map plus a freehand lasso (ports the
FiftyOne live_3d.html technique: project every point through Plotly's camera
matrices, ray-cast point-in-polygon through the full depth) and returns the
ids of the points enclosed by the last drawn lasso.

Depends on: streamlit + mapfig (palette only).
"""
from __future__ import annotations

from pathlib import Path

from streamlit.components.v1 import declare_component

from . import mapfig

_COMPONENT = declare_component(
    "lasso3d",
    path=str(Path(__file__).resolve().parent / "components" / "lasso3d"),
)


def render(map_df, color_by: str, *, key: str) -> list | None:
    """Render the 3D lasso map. Returns the ids selected by the last lasso
    (None until a lasso has been drawn since the component mounted)."""
    _, cmap = mapfig.palette_map(map_df, color_by)
    records = map_df[["id", "x3", "y3", "z3", "cluster"]].to_dict("records")
    points = [
        {"id": int(r["id"]), "x": float(r["x3"]), "y": float(r["y3"]),
         "z": float(r["z3"]), "cluster": int(r["cluster"])}
        for r in records
    ]
    colors = [cmap[str(v)] for v in map_df[color_by]]
    return _COMPONENT(points=points, colors=colors, key=key)