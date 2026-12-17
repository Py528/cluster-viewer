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


def decode_points(points) -> tuple[list[int], list[int]]:
    """Split a selection event into (object ids, centroid-clicked clusters).

    A point whose customdata is [cluster, "centroid"] is a centroid × click
    (select the whole cluster); anything else with customdata[0] is an object.
    """
    ids: list[int] = []
    clusters: list[int] = []
    for p in points:
        cd = p.get("customdata")
        if not cd or cd[0] is None:
            continue
        if len(cd) >= 2 and cd[1] == "centroid":
            clusters.append(int(cd[0]))
        else:
            ids.append(int(cd[0]))
    return ids, clusters