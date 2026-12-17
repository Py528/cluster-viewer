"""Drone Dataset Explorer — single-file Streamlit UI (v2, fixed).

Read-only consumer of the pipeline artifacts in data/:
  data/objects.parquet, data/embeddings.npy, data/corrections.csv, data/images/

If the artifacts are missing, the app generates a small in-memory placeholder
dataset (clearly labeled) so every view stays browsable.

Fixes vs. the first draft:
  1. corrections.csv gets a header row on first write.
  2. cluster_anchor argmaxes over cluster members only.
  3. bridge_ids restored to spec semantics (own cluster counts toward >= 2).
  4. "N selected" caption rendered exactly once per run.
  5. bridge_ids cached across reruns.
  6. Anchor similarity vector computed once per render, indexed per row.
  7. Radius tool draws a faint dotted ring around the anchor centroid on the
     map: the bounding circle of the inside objects. 2D distance only
     approximates embedding similarity, so the ring is a guide, not exact.
  8. "All-cluster rings" toggle: faint dotted ring + centroid marker around
     every cluster at once (bounding circle of members), so clusters can be
     compared without switching the anchor one by one.
  9. Map zoom: Zoom in / Zoom out / Reset buttons whose range lives in
     st.session_state["map_view"] and is applied to the figure axes. The
     chart call is kept identical to the known-good selection setup (no
     custom plotly config).
 10. Lasso/box selection resolves ids from customdata[0] of every selected
     point (same pattern as app.py). point_index/curve_number must NOT be
     used: px.scatter(color=...) makes one trace per color category, so
     curve 0 is only the first cluster and point_index is trace-local.
     Empty selections are not mirrored back (widget remounts report empty);
     clearing happens via the key-bumped "Clear selection" button.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors

DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
OBJECTS_PARQUET = DATA_DIR / "objects.parquet"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
CORRECTIONS_CSV = DATA_DIR / "corrections.csv"

GALLERY_PER_PAGE = 60
GALLERY_COLS = 6
MAP_SAMPLE_LIMIT = 20_000
KNN_K = 10

# Colorblind-safe palette (plotly "Safe" scheme).
PALETTE = [
    "#88CCEE", "#44AA99", "#117733", "#332288", "#DDAA33",
    "#EE6677", "#CCBB44", "#AA4499", "#999933", "#0077BB",
]

CATEGORICAL_COLS = ["category", "drone_type", "position", "size", "color", "cluster"]
COLOR_MAP_BY = ["cluster", "drone_type", "position", "size", "color", "category"]
EDITABLE_COLS = {
    "drone_type": ["quadcopter", "fixed-wing", "hexacopter", "helicopter", "unsure"],
    "position": ["ground", "flying", "unsure"],
    "color": ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple"],
}

st.set_page_config(page_title="Drone Dataset Explorer", layout="wide", initial_sidebar_state="expanded")


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def _placeholder_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Synthetic stand-in when pipeline artifacts are absent (seed fixed)."""
    rng = np.random.default_rng(42)
    n_clusters = 7
    n = 600
    # Centers drawn in a shared 8-d subspace so clusters touch in k-NN space
    # (independent Gaussians in 384-d would be near-orthogonal and disconnected).
    proj = rng.normal(size=(8, 384)) / np.sqrt(8)
    centers = rng.normal(size=(n_clusters, 8)) @ proj * 0.5
    labels = rng.integers(0, n_clusters, size=n)
    emb = centers[labels] + rng.normal(scale=1.2, size=(n, 384))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    per = -(-n // n_clusters)  # ceil so the concat covers at least n rows
    xs = np.concatenate([
        rng.normal(loc=c * 8, scale=2.0, size=(per,))
        for c in range(n_clusters)
    ])[:n] + rng.normal(scale=1.5, size=n)
    ys = rng.normal(scale=4.0, size=n)

    drone_types = rng.choice(["quadcopter", "fixed-wing", "hexacopter", "helicopter", "unsure"],
                             size=n, p=[0.45, 0.2, 0.1, 0.1, 0.15])
    positions = rng.choice(["ground", "flying", "unsure"], size=n, p=[0.35, 0.55, 0.1])
    sizes = rng.choice(["small", "medium", "large"], size=n, p=[0.5, 0.35, 0.15])
    colors = rng.choice(["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple"],
                        size=n, p=[0.25, 0.15, 0.15, 0.08, 0.08, 0.07, 0.1, 0.1, 0.02])
    clusters = np.where(rng.random(n) < 0.08, -1, labels)

    img_names = [f"ph_{i:05d}.jpg" for i in range(n)]
    df = pd.DataFrame({
        "id": np.arange(n),
        "image_file": img_names,
        "category": "drone",
        "bbox_x": rng.integers(0, 800, size=n),
        "bbox_y": rng.integers(0, 600, size=n),
        "bbox_w": rng.integers(10, 120, size=n),
        "bbox_h": rng.integers(10, 120, size=n),
        "area_px": rng.integers(200, 20_000, size=n),
        "area_frac": rng.random(n) * 0.05,
        "size": sizes,
        "context_path": [f"crops/context/{f}" for f in img_names],
        "masked_path": [f"crops/masked/{f}" for f in img_names],
        "color": colors,
        "brightness": rng.uniform(30, 230, size=n),
        "sharpness": rng.uniform(5, 400, size=n),
        "position": positions,
        "position_conf": rng.uniform(0.3, 1.0, size=n),
        "drone_type": drone_types,
        "type_conf": rng.uniform(0.3, 1.0, size=n),
        "cluster": clusters,
        "x": xs.astype(float),
        "y": ys.astype(float),
    })
    return df, emb.astype(np.float32)


def _apply_corrections(df: pd.DataFrame) -> pd.DataFrame:
    if not CORRECTIONS_CSV.exists():
        return df
    try:
        corr = pd.read_csv(CORRECTIONS_CSV, dtype={"id": int, "column": str, "value": str})
    except Exception:
        return df
    for _, row in corr.iterrows():
        oid, col, val = int(row["id"]), str(row["column"]), str(row["value"])
        if col in df.columns and 0 <= oid < len(df):
            df.loc[df["id"] == oid, col] = val
    return df


@st.cache_data(show_spinner="Loading dataset…")
def load_data() -> tuple[pd.DataFrame, np.ndarray, bool]:
    """Returns (table with corrections applied, embeddings, is_placeholder)."""
    if OBJECTS_PARQUET.exists():
        df = pd.read_parquet(OBJECTS_PARQUET).reset_index(drop=True)
        df = _apply_corrections(df)
        emb_path = EMBEDDINGS_NPY if EMBEDDINGS_NPY.exists() else None
        if emb_path is not None:
            emb = np.load(emb_path).astype(np.float32)
        else:  # parquet without embeddings: identity fallback keeps UI functional
            emb = np.eye(len(df), dtype=np.float32)
        return df, emb, False
    df, emb = _placeholder_data()
    return df, emb, True


# --------------------------------------------------------------------------
# Analysis building blocks (spec §2 semantics)
# --------------------------------------------------------------------------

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


# --------------------------------------------------------------------------
# Thumbnails
# --------------------------------------------------------------------------

def _placeholder_thumb(label: str, w: int = 160, h: int = 120) -> Image.Image:
    img = Image.new("RGB", (w, h), (235, 237, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([0, h - 18, w, h], fill=(200, 204, 210))
    d.text((6, 4), label, fill=(60, 60, 60))
    return img


def get_thumb(row: pd.Series, mode: str) -> Image.Image:
    """mode: 'context' | 'masked' | 'full'. Placeholder image if file missing."""
    if mode == "full":
        path = IMAGES_DIR / str(row.get("image_file", ""))
        if path.exists():
            img = Image.open(path).convert("RGB")
            x, y = int(row["bbox_x"]), int(row["bbox_y"])
            w, h = int(row["bbox_w"]), int(row["bbox_h"])
            d = ImageDraw.Draw(img)
            d.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
            return img.copy()
        img = Image.new("RGB", (320, 240), (225, 228, 233))
        d = ImageDraw.Draw(img)
        d.rectangle([40, 50, 40 + int(row["bbox_w"]), 50 + int(row["bbox_h"])],
                    outline=(230, 30, 30), width=3)
        d.text((6, 6), "image not found", fill=(90, 90, 90))
        return img
    path = Path(str(row.get("context_path") if mode == "context" else row.get("masked_path") or ""))
    if path.exists():
        return Image.open(path).convert("RGB")
    label = "context crop (missing)" if mode == "context" else "masked crop (missing)"
    return _placeholder_thumb(label)


# --------------------------------------------------------------------------
# Load + layout helpers
# --------------------------------------------------------------------------

df_all, emb, is_placeholder = load_data()

if is_placeholder:
    st.warning("Pipeline artifacts not found under `data/` — showing a generated "
               "**placeholder dataset** so you can browse the UI. Run the pipeline "
               "to populate `data/objects.parquet`, `data/embeddings.npy` and `data/images/`.")

COLOR_VALUES = sorted(df_all["color"].dropna().unique().tolist())

# --------------------------------------------------------------------------
# Sidebar — filters
# --------------------------------------------------------------------------

st.sidebar.title("Drone Dataset Explorer")

with st.sidebar.expander("Filters", expanded=True):
    sel_category = st.multiselect("Category", sorted(df_all["category"].unique()))
    sel_type = st.multiselect("Drone type", sorted(df_all["drone_type"].unique()))
    sel_position = st.multiselect("Position", sorted(df_all["position"].unique()))
    sel_size = st.multiselect("Size", ["small", "medium", "large"])
    sel_color = st.multiselect("Color", COLOR_VALUES)
    sel_cluster = st.multiselect("Cluster", sorted(df_all["cluster"].unique()),
                                 help="-1 marks noise / outliers")
    b_lo, b_hi = st.slider("Brightness", 0.0, 255.0,
                           (float(df_all["brightness"].min()), float(df_all["brightness"].max())))
    s_lo, s_hi = st.slider("Sharpness", 0.0, float(df_all["sharpness"].max()) or 1.0,
                           (float(df_all["sharpness"].min()), float(df_all["sharpness"].max())))

color_by = st.sidebar.selectbox("Color map by", COLOR_MAP_BY)

mask = pd.Series(True, index=df_all.index)
if sel_category:
    mask &= df_all["category"].isin(sel_category)
if sel_type:
    mask &= df_all["drone_type"].isin(sel_type)
if sel_position:
    mask &= df_all["position"].isin(sel_position)
if sel_size:
    mask &= df_all["size"].isin(sel_size)
if sel_color:
    mask &= df_all["color"].isin(sel_color)
if sel_cluster:
    mask &= df_all["cluster"].isin(sel_cluster)
mask &= df_all["brightness"].between(b_lo, b_hi)
mask &= df_all["sharpness"].between(s_lo, s_hi)

shown = df_all[mask].copy()

# --------------------------------------------------------------------------
# Sidebar — radius tool
# --------------------------------------------------------------------------

sims_all: np.ndarray | None = None  # anchor similarity vector for this render
ring_spec: tuple[float, float, float] | None = None  # (cx, cy, r) map-space ring
all_ring_spec: tuple[list, list] | None = None  # ([(cx, cy, r) per cluster], centroids)

with st.sidebar.expander("Radius tool", expanded=True):
    cluster_numbers = sorted([c for c in df_all["cluster"].unique() if c != -1])
    anchor_mode = st.selectbox("Anchor", ["none", "current selection"] +
                               [f"cluster {c}" for c in cluster_numbers])
    threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.7, 0.01)
    mode = st.radio("Mode", ["keep inside", "remove inside"], horizontal=True,
                    label_visibility="collapsed")
    show_all_rings = st.checkbox("All-cluster rings", value=True,
                                 help="Faint dotted ring around every cluster centroid, "
                                      "all at once")

    anchor_ids: tuple[int, ...] = ()
    if anchor_mode == "current selection":
        anchor_ids = tuple(st.session_state.get("selected_ids", []))
    elif anchor_mode.startswith("cluster "):
        c = int(anchor_mode.split()[-1])
        anchor_ids = tuple(df_all.loc[df_all["cluster"] == c, "id"].tolist())

    radius_skip = anchor_mode == "current selection" and not anchor_ids
    inside_count = 0
    if anchor_mode != "none" and not radius_skip:
        sims_all = similarity_to(emb, anchor_ids)
        inside_mask = sims_all >= threshold
        inside_count = int(inside_mask.sum())
        st.caption(f"**{inside_count}** objects are inside the radius")
        if mode == "keep inside":
            shown = shown[inside_mask[shown["id"].to_numpy()]]
        else:
            shown = shown[~inside_mask[shown["id"].to_numpy()]]
        # Ring geometry for the map: circle centered on the anchor centroid
        # that encloses every inside object (max 2D distance to it).
        if inside_count > 0:
            anchor_xy = df_all.loc[df_all["id"].isin(anchor_ids), ["x", "y"]]
            inside_xy = df_all[inside_mask][["x", "y"]]
            cx, cy = float(anchor_xy["x"].mean()), float(anchor_xy["y"].mean())
            r = float(np.hypot(inside_xy["x"].to_numpy() - cx,
                               inside_xy["y"].to_numpy() - cy).max())
            if r > 1e-9:
                ring_spec = (cx, cy, r)
    elif radius_skip:
        st.info("Select objects on the map first to use them as the radius anchor.")

    if show_all_rings:
        # One faint ring per cluster: bounding circle of its members around
        # their centroid, so all clusters are visible at once.
        clustered = df_all[df_all["cluster"] != -1]
        cluster_rings, cluster_centers = [], []
        for _, grp in clustered.groupby("cluster"):
            gx, gy = grp["x"].to_numpy(), grp["y"].to_numpy()
            cx, cy = float(gx.mean()), float(gy.mean())
            r = float(np.hypot(gx - cx, gy - cy).max())
            cluster_centers.append((cx, cy))
            if r > 1e-9:
                cluster_rings.append((cx, cy, r))
        all_ring_spec = (cluster_rings, cluster_centers)

# --------------------------------------------------------------------------
# Sidebar — counters + download
# --------------------------------------------------------------------------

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

# --------------------------------------------------------------------------
# Selection state
# --------------------------------------------------------------------------

if "selected_ids" not in st.session_state:
    st.session_state.selected_ids = []
if "gal_page" not in st.session_state:
    st.session_state.gal_page = 0

sel_count = len(st.session_state.selected_ids)

# ---- Map zoom: explicit view range kept in session_state so it survives
# reruns; None means autoscale. Wheel/modebar zoom is layered on top. ----
if "map_view" not in st.session_state:
    st.session_state.map_view = {"x": None, "y": None}
if "map_key_seed" not in st.session_state:
    st.session_state.map_key_seed = 0  # bumped to force-rebuild the chart (deselect)


def _full_extent():
    """Padded (x, y) extent over ALL objects — the 'reset' baseline."""
    x0, x1 = float(df_all["x"].min()), float(df_all["x"].max())
    y0, y1 = float(df_all["y"].min()), float(df_all["y"].max())
    px, py = (x1 - x0) * 0.05 + 1e-9, (y1 - y0) * 0.05 + 1e-9
    return (x0 - px, x1 + px), (y0 - py, y1 + py)


# --------------------------------------------------------------------------
# Map
# --------------------------------------------------------------------------

map_header_l, map_header_r = st.columns([3, 1])
map_header_l.subheader("Object map (2D embedding)")
if map_header_r.button("Clear selection", disabled=sel_count == 0,
                       use_container_width=True):
    st.session_state.selected_ids = []
    # Bump the chart key so plotly rebuilds the widget and drops its
    # client-side lasso/box selection — Streamlit cannot clear that otherwise.
    st.session_state.map_key_seed += 1
    st.rerun()
sel_caption = map_header_r.empty()  # rendered once, after selection is final

# ---- Zoom controls (deterministic) + scroll/modebar on the chart ----
(fx0, fx1), (fy0, fy1) = _full_extent()
_vx, _vy = st.session_state.map_view["x"], st.session_state.map_view["y"]
cur_x = _vx if _vx is not None else (fx0, fx1)
cur_y = _vy if _vy is not None else (fy0, fy1)
z_in, z_out, z_reset, _spacer = st.columns([1, 1, 1, 5])
if z_in.button("Zoom in", width="stretch", help="Zoom in around the view centre"):
    ccx, ccy = (cur_x[0] + cur_x[1]) / 2, (cur_y[0] + cur_y[1]) / 2
    hx, hy = (cur_x[1] - cur_x[0]) / 2 * 0.6, (cur_y[1] - cur_y[0]) / 2 * 0.6
    st.session_state.map_view = {"x": (ccx - hx, ccx + hx), "y": (ccy - hy, ccy + hy)}
    st.rerun()
if z_out.button("Zoom out", width="stretch", help="Zoom out around the view centre"):
    ccx, ccy = (cur_x[0] + cur_x[1]) / 2, (cur_y[0] + cur_y[1]) / 2
    hx, hy = (cur_x[1] - cur_x[0]) / 2 / 0.6, (cur_y[1] - cur_y[0]) / 2 / 0.6
    st.session_state.map_view = {"x": (ccx - hx, ccx + hx), "y": (ccy - hy, ccy + hy)}
    st.rerun()
if z_reset.button("Reset view", width="stretch", help="Back to autoscale over all objects"):
    st.session_state.map_view = {"x": None, "y": None}
    st.rerun()
st.caption("Zoom with the buttons above · Reset view restores the full extent.")

map_df = shown
if len(shown) > MAP_SAMPLE_LIMIT:
    map_df = shown.sample(MAP_SAMPLE_LIMIT, random_state=42).reset_index(drop=True)
    st.caption(f"Map shows a random sample of {MAP_SAMPLE_LIMIT:,} of {len(shown):,} objects "
               "(filtering and computations use all objects).")
else:
    map_df = shown.reset_index(drop=True)

if len(map_df) == 0:
    st.info("No objects match the current filters. Loosen a filter or clear the radius tool.")
else:
    map_df["map_color"] = map_df[color_by].astype(str)
    unique_vals = sorted(map_df["map_color"].unique(),
                         key=lambda v: (v == "-1", v))  # outliers (-1) last
    cmap = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(unique_vals)}

    # Plotly gotcha: dataset has a column literally named `color`, which collides
    # with plotly's `color=` argument — hence the temp `map_color` column.
    fig = px.scatter(
        map_df, x="x", y="y", color="map_color",
        color_discrete_map=cmap, category_orders={"map_color": unique_vals},
        custom_data=["id", "drone_type", "cluster"],
        labels={"x": "", "y": "", "map_color": color_by},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.85),
                      hovertemplate=("id %{customdata[0]} | %{customdata[1]}"
                                     "<br>cluster %{customdata[2]}<extra></extra>"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(itemsizing="constant", orientation="h",
                                  yanchor="bottom", y=1.0, x=0),
                      template="plotly_white")

    # Apply any explicit zoom range set by the buttons (None = autoscale).
    # plotly 7 has update_xaxes/update_yaxes (plural), not the old singular.
    _vx, _vy = st.session_state.map_view["x"], st.session_state.map_view["y"]
    if _vx is not None:
        fig.update_xaxes(range=[_vx[0], _vx[1]])
    if _vy is not None:
        fig.update_yaxes(range=[_vy[0], _vy[1]])

    # All-cluster rings first, then the anchor ring on top. All added after
    # update_traces so the scatter's marker styling is untouched.
    if all_ring_spec is not None:
        cluster_rings, cluster_centers = all_ring_spec
        theta = np.linspace(0.0, 2.0 * np.pi, 121)
        rx, ry = [], []
        for cx, cy, r in cluster_rings:
            rx.extend((cx + r * np.cos(theta)).tolist())
            ry.extend((cy + r * np.sin(theta)).tolist())
            rx.append(np.nan)  # gap so rings stay separate lines
            ry.append(np.nan)
        if rx:
            fig.add_trace(go.Scatter(
                x=rx, y=ry, mode="lines", connectgaps=False,
                line=dict(color="rgba(120, 120, 120, 0.4)", width=1, dash="dot"),
                hoverinfo="skip", showlegend=False))
        if cluster_centers:
            fig.add_trace(go.Scatter(
                x=[c[0] for c in cluster_centers],
                y=[c[1] for c in cluster_centers],
                mode="markers",
                marker=dict(size=7, color="rgba(120, 120, 120, 0.65)", symbol="x"),
                hoverinfo="skip", showlegend=False))

    # Faint dotted ring around the anchor centroid.
    if ring_spec is not None:
        cx, cy, r = ring_spec
        theta = np.linspace(0.0, 2.0 * np.pi, 121)
        fig.add_trace(go.Scatter(
            x=cx + r * np.cos(theta), y=cy + r * np.sin(theta), mode="lines",
            line=dict(color="rgba(120, 120, 120, 0.55)", width=1.5, dash="dot"),
            hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[cx], y=[cy], mode="markers",
            marker=dict(size=8, color="rgba(120, 120, 120, 0.8)", symbol="x"),
            hovertemplate="radius centroid<extra></extra>", showlegend=False))

    event = st.plotly_chart(
        fig, use_container_width=True, key=f"map_{st.session_state.map_key_seed}",
        on_select="rerun", selection_mode=("points", "box", "lasso"),
    )
    sel = event.selection if event is not None else None
    # NOTE: do NOT mirror an empty selection back into selected_ids. The chart
    # widget id is hashed from the figure spec, so any spec change (filters,
    # zoom range, rings) remounts the widget and reports an empty selection —
    # that is not a user deselect. Clearing is done via the key-bumped
    # "Clear selection" button only.
    if sel and sel.points:
        # Read ids from customdata[0] of every selected point (same pattern as
        # app.py). Do NOT use point_index/curve_number: px.scatter makes one
        # trace per color category, so curve 0 is only the first cluster and
        # point_index is trace-local — a multi-cluster lasso would map to
        # nothing (or to the wrong rows). Ring/centroid traces carry no
        # customdata, so they drop out here.
        picked = [int(p["customdata"][0]) for p in sel.points
                  if p.get("customdata") and p["customdata"][0] is not None]
        if picked:
            st.session_state.selected_ids = picked
            sel_count = len(picked)

    if all_ring_spec is not None:
        st.caption("Dotted rings around each cluster: bounding circle of its members, "
                   "centered on the cluster centroid (2D map only).")
    if ring_spec is not None:
        st.caption(f"Dotted ring: circle around the anchor centroid enclosing all "
                   f"{inside_count} objects inside the radius (r = {ring_spec[2]:.2f} "
                   "map units). 2D distance only approximates embedding similarity.")

if sel_count:
    sel_caption.caption(f"{sel_count} selected")

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

tab_gallery, tab_charts, tab_path, tab_edit = st.tabs(
    ["Gallery", "Charts", "Path", "Edit / Corrections"])


def similarity_caption(row: pd.Series) -> str:
    # sims computed once per render (fix 6); ids are 0..N-1 per data contract.
    if sims_all is None:
        return "sim —"
    return f"sim {float(sims_all[int(row['id'])]):.3f}"


def show_thumb_grid(src: pd.DataFrame, page: int, n_pages: int, mode: str):
    start = page * GALLERY_PER_PAGE
    chunk = src.iloc[start:start + GALLERY_PER_PAGE]
    for row_start in range(0, len(chunk), GALLERY_COLS):
        cols = st.columns(GALLERY_COLS)
        for j, col in enumerate(cols):
            row = chunk.iloc[row_start + j] if row_start + j < len(chunk) else None
            with col:
                if row is None:
                    st.empty()
                    continue
                col.image(get_thumb(row, mode), use_container_width=True)
                col.caption(f"{int(row['id'])} | {row['drone_type']} | "
                            f"cluster {int(row['cluster'])} | {similarity_caption(row)}")
    prev_c, mid_c, next_c = st.columns([1, 2, 1])
    if prev_c.button("Prev", disabled=page == 0, use_container_width=True):
        st.session_state.gal_page -= 1
        st.rerun()
    mid_c.caption(f"Page {page + 1} / {max(n_pages, 1)} — showing {len(chunk)} of {len(src)} objects")
    if next_c.button("Next", disabled=page >= n_pages - 1, use_container_width=True):
        st.session_state.gal_page += 1
        st.rerun()


# ----- Gallery -----
with tab_gallery:
    source = shown[shown["id"].isin(st.session_state.selected_ids)] if sel_count else shown
    if len(source) == 0:
        st.info("Nothing to show. Adjust the filters or select objects on the map.")
    else:
        if sel_count:
            st.caption(f"Gallery shows the **{sel_count} selected** objects. "
                       "Clear the selection to see all shown objects.")
        else:
            st.caption("No selection — showing all objects that pass the filters.")
        crop_mode = st.radio("Crop view", ["context crop", "masked crop", "full image with box"],
                             horizontal=True)
        mode = {"context crop": "context", "masked crop": "masked",
                "full image with box": "full"}[crop_mode]
        n_pages = (len(source) + GALLERY_PER_PAGE - 1) // GALLERY_PER_PAGE
        st.session_state.gal_page = min(st.session_state.gal_page, max(n_pages - 1, 0))
        show_thumb_grid(source, st.session_state.gal_page, n_pages, mode)

# ----- Charts -----
with tab_charts:
    if len(shown) == 0:
        st.info("No objects match the current filters — nothing to chart.")
    else:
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
            if len(df_all) > 30_000:
                st.caption("Bridge computation skipped above 30k objects.")
            else:
                bridges = bridge_ids(emb, tuple(df_all["cluster"].to_numpy()))
                in_view = [b for b in bridges if b in set(shown["id"].tolist())]
                st.caption(f"{len(bridges)} bridges overall, {len(in_view)} in the current view. "
                           "These objects sit between two or more clusters in embedding space.")
                if in_view[:24]:
                    bsrc = df_all[df_all["id"].isin(in_view[:24])].reset_index(drop=True)
                    for row_start in range(0, len(bsrc), GALLERY_COLS):
                        cols = st.columns(GALLERY_COLS)
                        for j, col in enumerate(cols):
                            row = bsrc.iloc[row_start + j] if row_start + j < len(bsrc) else None
                            with col:
                                if row is None:
                                    continue
                                col.image(get_thumb(row, "masked"), use_container_width=True)
                                col.caption(f"id {int(row['id'])} | cluster {int(row['cluster'])}")

# ----- Path -----
with tab_path:
    if len(cluster_numbers) < 2:
        st.info("Need at least two clusters to build a path.")
    else:
        pcol1, pcol2 = st.columns(2)
        start_cluster = pcol1.selectbox("Cluster A", cluster_numbers, index=0)
        end_cluster = pcol2.selectbox("Cluster B", cluster_numbers,
                                      index=min(1, len(cluster_numbers) - 1))
        if start_cluster == end_cluster:
            st.info("Pick two different clusters.")
        else:
            start_members = tuple(df_all.loc[df_all["cluster"] == start_cluster, "id"].tolist())
            end_members = tuple(df_all.loc[df_all["cluster"] == end_cluster, "id"].tolist())
            start_id = cluster_anchor(emb, start_members)
            end_id = cluster_anchor(emb, end_members)
            path = path_between(emb, start_id, end_id)
            if not path:
                st.warning("No path found between these clusters in the embedding graph.")
            else:
                psrc = df_all[df_all["id"].isin(path)].set_index("id").loc[path].reset_index()
                st.caption(f"Path of {len(path)} objects from cluster {start_cluster} "
                           f"to cluster {end_cluster}.")
                for row_start in range(0, len(psrc), GALLERY_COLS):
                    cols = st.columns(GALLERY_COLS)
                    for j, col in enumerate(cols):
                        row = psrc.iloc[row_start + j] if row_start + j < len(psrc) else None
                        with col:
                            if row is None:
                                continue
                            col.image(get_thumb(row, "context"), use_container_width=True)
                            arrow = " → " if row_start + j < len(psrc) - 1 else ""
                            col.caption(f"id {int(row['id'])} | cluster {int(row['cluster'])}{arrow}")

# ----- Edit / Corrections -----
with tab_edit:
    if sel_count == 0:
        st.info("Select one or more objects on the map (point, box or lasso), "
                "then correct their labels here.")
    else:
        st.caption(f"{sel_count} object(s) selected.")
        ecol1, ecol2 = st.columns(2)
        target_id = ecol1.selectbox("Object", st.session_state.selected_ids,
                                    format_func=lambda v: f"id {v}")
        edit_col = ecol2.selectbox("Field", list(EDITABLE_COLS))
        new_value = st.selectbox("New value", EDITABLE_COLS[edit_col])
        current = df_all.loc[df_all["id"] == target_id, edit_col]
        current = current.iloc[0] if len(current) else "?"
        st.write(f"Current value: **{current}** → new value: **{new_value}**")
        if st.button("Save correction"):
            new_file = not CORRECTIONS_CSV.exists()
            CORRECTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
            with CORRECTIONS_CSV.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new_file:  # fix 1: header on first write
                    w.writerow(["id", "column", "value"])
                w.writerow([int(target_id), edit_col, new_value])
            st.cache_data.clear()
            st.success(f"Saved: id {target_id}, {edit_col} = {new_value}. "
                       "The correction is applied on every load.")
    n_corr = 0
    if CORRECTIONS_CSV.exists():
        try:
            n_corr = sum(1 for _ in CORRECTIONS_CSV.open())
        except Exception:
            n_corr = 0
    st.caption(f"{max(n_corr - 1, 0)} correction(s) saved in data/corrections.csv "
               "(id-keyed; clear the file when the dataset changes).")