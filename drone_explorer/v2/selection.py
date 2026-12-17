"""Pure selection-event decoding. No streamlit.

Depends on: nothing.
"""
from __future__ import annotations


def ids_from_points(points) -> list[int]:
    """Object ids from a plotly selection event's point list.

    Reads customdata[0] (the id) of every point that carries customdata —
    the same contract app.py uses. Do NOT use point_index/curve_number:
    px.scatter(color=...) emits one trace per color category, so curve 0 is
    only the first category and point_index is trace-local. Ring/centroid
    traces carry no customdata and drop out here.
    """
    return [int(p["customdata"][0]) for p in points
            if p.get("customdata") and p["customdata"][0] is not None]