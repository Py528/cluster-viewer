"""Drone Dataset Explorer — alternate UI (v2).

Read-only consumer of the pipeline artifacts in data/:
  data/objects.parquet, data/embeddings.npy, data/corrections.csv, data/images/

If the artifacts are missing, the app generates a small in-memory placeholder
dataset (clearly labeled) so every view stays browsable.

Architecture: this file only COMPOSES components from the v2/ package — all
logic lives in single-concern modules (see v2/__init__.py for the dependency
rules). Pure components (geometry, selection, mapfig, filters.apply_filters)
are unit-testable without streamlit; all session state goes through v2.state.

Notable behaviors (regression-tested — see tests/test_v2_components.py and
the browser suite in tests/):
  * Lasso/box selection resolves ids via customdata (v2.selection), never
    point_index/curve_number — px.scatter emits one trace per color category.
    Empty selection reports are NOT mirrored back (widget remounts report
    empty); clearing happens via the key-bumped "Clear selection" button.
  * 3D map: custom Streamlit component (v2/lasso3d wrapper +
    v2/components/lasso3d) with a freehand lasso — every point is projected
    through Plotly's camera matrices and ray-cast point-in-polygon (the
    FiftyOne live_3d technique); selected ids come back over the component
    return channel.
  * Map zoom: scroll wheel (plotly config) + Zoom in/out/Reset buttons whose
    range lives in v2.state and is applied to the figure axes (v2.mapfig).
  * Radius tool: pick a cluster -> an × marks its 2D centroid and one circle
    (radius r) is drawn around it; keep/remove points by 2D distance to the
    centroid (inside/outside counts shown). Equal aspect (scaleanchor) keeps
    the circle round (v2.radius + v2.mapfig).
  * Area filter: min/max number inputs over the NORMALIZED detection area
    (area_frac = (bw/img_w)*(bh/img_h), fraction of image area), matching the
    0..1 scale the YOLO detections are normalized to — no denormalization.
   * Custom clustering (sidebar toggle): re-groups the embeddings with k-means
     into a user-chosen number of clusters. The 2D map is the UMAP projection of
     the embeddings (cluster-independent), so points keep their positions and the
     new groups show as a recolour (v2.clustering).
"""
import json
import sys
from pathlib import Path

# Make `v2` importable whether launched via `streamlit run` or AppTest.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from v2 import (clustering, coords, data, export, filters, lasso3d, layout,
                mapfig, radius, selection, state, zoom)
from v2.config import cfg
from v2.tabs import charts, edit, gallery, overview, pathtab, problems

st.set_page_config(page_title="Drone Dataset Explorer", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

df_all, emb, is_placeholder = data.load_data()
if is_placeholder:
    st.warning("Pipeline artifacts not found under `data/` — showing a generated "
               "**placeholder dataset** so you can browse the UI. Run the pipeline "
               "to populate `data/objects.parquet`, `data/embeddings.npy` and `data/images/`.")

# ---------------------------------------------------------------------------
# State + filters
# ---------------------------------------------------------------------------

state.ensure_defaults()
# Custom clustering (optional): replaces the cluster column before anything
# that reads it (filters, map, overview, radius) runs.
df_all = clustering.apply(df_all, emb)
# 3D map (PCA-3D, FiftyOne-style) by default; 2D keeps the zoom/radius/spread.
use_3d = st.sidebar.toggle("3D map", value=True)
if use_3d:
    _c3 = coords.pca3(emb)
    df_all["x3"], df_all["y3"], df_all["z3"] = _c3[:, 0], _c3[:, 1], _c3[:, 2]
if not use_3d:
    df_all = layout.render(df_all)  # spread is a 2D-only control
sel, color_by = filters.render(df_all)
shown = filters.apply_filters(df_all, sel)

# ---------------------------------------------------------------------------
# Radius tool (2D only)
# ---------------------------------------------------------------------------

if use_3d:
    radius_res = radius.RadiusResult(shown=shown)
else:
    radius_res = radius.render(df_all, shown)
shown = radius_res.shown

# ---------------------------------------------------------------------------
# Sidebar counters + download
# ---------------------------------------------------------------------------

c1, c2 = st.sidebar.columns(2)
c1.metric("Shown", f"{len(shown):,}")
c2.metric("Total", f"{len(df_all):,}")
c3, c4 = st.sidebar.columns(2)
c3.metric("Clusters", f"{shown.loc[shown['cluster'] != -1, 'cluster'].nunique():,}")
c4.metric("Outliers", f"{int((shown['cluster'] == -1).sum()):,}")

st.sidebar.download_button(
    "Download shown objects (CSV)",
    data=shown.to_csv(index=False).encode("utf-8"),
    file_name="drone_objects_shown.csv",
    mime="text/csv",
    use_container_width=True,
)

# COCO export: shown + non-excluded objects, original masks + corrected attrs.
_export_df = shown
if "excluded" in shown.columns:
    _export_df = shown[shown["excluded"].astype(str) != "yes"]
_coco_bytes = json.dumps(export.build_coco(_export_df)).encode("utf-8")
st.sidebar.download_button(
    f"Download COCO JSON ({len(_export_df):,} non-excluded)",
    data=_coco_bytes,
    file_name="drone_objects_coco.json",
    mime="application/json",
    use_container_width=True,
    help="Shown, non-excluded objects as COCO: original masks + corrected "
         "attributes (drone_type/color/position/size).",
)

# ---------------------------------------------------------------------------
# Map: header, zoom controls, figure, selection handling
# ---------------------------------------------------------------------------

sel_count = len(state.get_selection())
map_header_l, map_header_r = st.columns([3, 1])
map_header_l.subheader("Object map (3D embedding)" if use_3d
                       else "Object map (2D embedding)")
# The button is rendered into this placeholder AFTER the chart event is
# processed (see below): a lasso arrives mid-run, so rendering the button at
# the top would freeze its disabled state at the pre-selection value.
clear_btn_holder = map_header_r.empty()
sel_caption = map_header_r.empty()  # rendered once, after selection is final

if not use_3d:
    zoom.render(df_all)

map_df = shown
sample_limit = cfg().map.sample_limit
if len(shown) > sample_limit:
    map_df = shown.sample(sample_limit, random_state=42).reset_index(drop=True)
    st.caption(f"Map shows a random sample of {sample_limit:,} of "
               f"{len(shown):,} objects (filtering and computations use all "
               "objects).")
else:
    map_df = shown.reset_index(drop=True)

if len(map_df) == 0:
    st.info("No objects match the current filters. Loosen a filter or clear "
            "the radius tool.")
else:
    if use_3d:
        # 3D map = custom component with a freehand lasso (Plotly has no 3D
        # lasso). It returns the ids enclosed by the last drawn loop; the key
        # carries the map key seed so Clear selection remounts (and clears
        # the drawn loop) just like the 2D chart.
        picked = lasso3d.render(map_df, color_by, key=state.chart_key())
        if picked:
            state.set_selection(picked)
            sel_count = len(picked)
    else:
        view = state.get_view()
        fig = mapfig.build_map_figure(
            map_df, color_by,
            x_range=view["x"], y_range=view["y"],
            circles=radius_res.circles,
        )
        event = st.plotly_chart(
            fig, use_container_width=True, key=state.chart_key(),
            on_select="rerun", selection_mode=("points", "box", "lasso"),
            config={"scrollZoom": True},  # wheel zoom; passes through untouched
        )
        sel_ev = event.selection if event is not None else None
        # Do NOT mirror an empty selection back: the chart widget id is hashed
        # from the figure spec, so any spec change (filters, zoom, rings)
        # remounts the widget and reports an empty selection — that is not a
        # user deselect. Clearing is done via the "Clear selection" button only.
        if sel_ev and sel_ev.points:
            picked, clusters = selection.decode_points(sel_ev.points)
            # A centroid × click selects the whole cluster it belongs to.
            if clusters:
                picked = sorted(set(picked) | set(
                    df_all[df_all["cluster"].isin(clusters)]["id"].tolist()))
            if picked:
                state.set_selection(picked)
                sel_count = len(picked)

    radius.render_ring_captions(radius_res)
    if use_3d:
        st.caption("3D lasso: click the **lasso** button on the chart, draw a "
                   "loop around points and release — every point inside the "
                   "loop (at any depth) is selected. Clear with the "
                   "**Clear selection** button above the map.")
    else:
        st.caption("Legend double-click only hides traces in this chart; to "
                   "scope every view (gallery, charts, …) to one or more "
                   "clusters use the sidebar **Cluster** filter.")

# Clear-selection button: rendered here (after any selection update) so its
# disabled state always matches the live selection.
with clear_btn_holder.container():
    if st.button("Clear selection", disabled=sel_count == 0,
                 use_container_width=True):
        state.clear_selection()  # also bumps the chart key seed (widget rebuild)
        st.rerun()

if sel_count:
    sel_caption.caption(f"{sel_count} selected")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_gallery, tab_charts, tab_path, tab_edit, tab_problems = st.tabs(
    ["Overview", "Gallery", "Charts", "Path", "Edit", "Problems"])
cluster_numbers = sorted([c for c in df_all["cluster"].unique() if c != -1])
with tab_overview:
    overview.render(df_all, emb)
with tab_gallery:
    gallery.render(shown, None, state.get_selection())
with tab_charts:
    charts.render(shown, df_all, emb)
with tab_path:
    pathtab.render(df_all, emb, cluster_numbers)
with tab_edit:
    edit.render(df_all, state.get_selection())
with tab_problems:
    problems.render(df_all, emb)