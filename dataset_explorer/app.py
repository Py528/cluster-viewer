"""Tasks 8-13: Streamlit explorer app.

Filters (AND-combined), map with selection, Gallery, radius tool,
outliers/bridges toggles, Path, Charts, Edit (corrections), download.
"""
import csv
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw

from analysis import similarity_to, bridge_ids, path_between

CORRECTIONS_PATH = "data/corrections.csv"
COLUMN_VALUES = {
    "drone_type": ["quadcopter", "fixed-wing", "hexacopter", "helicopter", "unsure"],
    "position": ["ground", "flying", "unsure"],
    "color": ["black", "white", "gray", "red", "orange", "yellow", "green",
              "blue", "purple"],
}


@st.cache_data
def load_objects():
    df = pd.read_parquet("data/objects.parquet").sort_values("id").reset_index(drop=True)
    if os.path.exists(CORRECTIONS_PATH):
        applied = skipped = 0
        with open(CORRECTIONS_PATH) as f:
            for row in csv.DictReader(f):
                oid = int(row["id"])
                if oid in df.index and row["column"] in df.columns:
                    df.loc[oid, row["column"]] = row["value"]
                    applied += 1
                else:
                    skipped += 1
        if skipped:
            st.warning(f"{skipped} correction rows skipped (id or column not in table)")
    return df


@st.cache_data
def load_embeddings():
    return np.load("data/embeddings.npy")


@st.cache_data
def compute_bridges(emb, clusters):
    return bridge_ids(emb, clusters)


def scatter_fig(view, color_by):
    # the dataset has a column named "color", which collides with plotly's
    # color= argument name; put the chosen column in a temp name first
    v = view.copy()
    v["_color_by_"] = v[color_by].astype(str)
    return px.scatter(v, x="x", y="y", color="_color_by_",
                      custom_data=["id"], render_mode="webgl",
                      hover_data=["category", "size", "color", "position", "cluster"])


def sidebar(df):
    st.sidebar.header("Filters")
    sel = {}
    for col in ["category", "drone_type", "position", "size", "color", "cluster"]:
        options = sorted(df[col].astype(str).unique().tolist())
        sel[col] = st.sidebar.multiselect(col, options, key=f"f_{col}")
    b0, b1 = float(df["brightness"].min()), float(df["brightness"].max())
    s0, s1 = float(df["sharpness"].min()), float(df["sharpness"].max())
    b_range = st.sidebar.slider("brightness", b0, b1, (b0, b1), key="s_brightness")
    s_range = st.sidebar.slider("sharpness", s0, s1, (s0, s1), key="s_sharpness")
    color_by = st.sidebar.selectbox("Color map by",
                                    ["cluster", "drone_type", "position", "size",
                                     "color", "category"], key="color_by")

    st.sidebar.header("Radius tool")
    clusters = sorted(int(c) for c in df["cluster"].unique() if c != -1)
    anchor = st.sidebar.selectbox("Anchor", ["none", "current selection"] + clusters,
                                  key="radius_anchor")
    threshold = st.sidebar.slider("Similarity threshold", 0.0, 1.0, 0.7,
                                  key="radius_threshold")
    mode = st.sidebar.radio("Mode", ["keep inside", "remove inside"],
                            key="radius_mode")

    only_outliers = st.sidebar.checkbox("Only outliers", key="t_outliers")
    only_bridges = st.sidebar.checkbox("Only bridges", key="t_bridges")
    return (sel, b_range, s_range, color_by, anchor, threshold, mode,
            only_outliers, only_bridges)


def apply_filters(df, sel, b_range, s_range):
    view = df
    for col, chosen in sel.items():
        if chosen:
            view = view[view[col].astype(str).isin(chosen)]
    view = view[view["brightness"].between(b_range[0], b_range[1])]
    view = view[view["sharpness"].between(s_range[0], s_range[1])]
    return view


def apply_radius(view, df, emb, anchor, threshold, mode, selected):
    """Radius filter. Similarity is computed on ALL objects, then applied.

    Returns (view, inside_count or None). Anchor 'current selection' with
    nothing selected skips the filter (override 4).
    """
    if anchor == "none":
        return view, None
    if anchor == "current selection":
        if not selected:
            return view, None
        anchor_ids = list(selected)
    else:
        anchor_ids = df.index[df["cluster"] == anchor].tolist()
        if not anchor_ids:
            return view, None
    sim = similarity_to(emb, anchor_ids)
    inside_ids = set(df.index[sim >= threshold].tolist())
    n_inside = len(inside_ids)
    if mode == "keep inside":
        view = view[view.index.isin(inside_ids)]
    else:
        view = view[~view.index.isin(inside_ids)]
    return view, n_inside


def full_image_with_box(row, images_dir="data/images"):
    img = Image.open(os.path.join(images_dir, row["image_file"])).convert("RGB")
    draw = ImageDraw.Draw(img)
    x, y, w, h = row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]
    draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
    return img


def gallery(tab_df, emb, anchor_ids):
    mode = st.radio("crop", ["context crop", "masked crop", "full image with box"],
                    horizontal=True, key="gallery_mode")
    per_page, per_row = 60, 6
    pages = max(1, -(-len(tab_df) // per_page))
    page = st.selectbox("page", list(range(1, pages + 1)), key="gallery_page")
    chunk = tab_df.iloc[(page - 1) * per_page: page * per_page]

    sim = None
    if anchor_ids is not None and len(anchor_ids) > 0:
        sim = similarity_to(emb, anchor_ids)

    for i in range(0, len(chunk), per_row):
        cols = st.columns(per_row)
        for col, (_, r) in zip(cols, chunk.iloc[i:i + per_row].iterrows()):
            if mode == "context crop":
                img = r["context_path"]
            elif mode == "masked crop":
                img = r["masked_path"]
            else:
                img = full_image_with_box(r)
            sim_txt = f" | sim {sim[int(r['id'])]:.3f}" if sim is not None else ""
            col.image(img, caption=(f"id {int(r['id'])} | {r['drone_type']} | "
                                    f"cluster {int(r['cluster'])}{sim_txt}"),
                      width="stretch")


def path_tab(df, emb):
    clusters = sorted(df["cluster"].unique().tolist())
    c_a = st.selectbox("cluster A", clusters, key="path_a")
    c_b = st.selectbox("cluster B", clusters, key="path_b")
    if c_a == c_b:
        st.write("Pick two different clusters.")
        return
    ids_a = df.index[df["cluster"] == c_a].tolist()
    ids_b = df.index[df["cluster"] == c_b].tolist()
    sim_a = similarity_to(emb, ids_a)
    sim_b = similarity_to(emb, ids_b)
    start = int(ids_a[int(np.argmax(sim_a[ids_a]))])
    end = int(ids_b[int(np.argmax(sim_b[ids_b]))])
    path = path_between(emb, start, end)
    if not path:
        st.write("no path found")
        return
    st.write(f"path: {len(path)} objects, cluster {c_a} -> {c_b}")
    for i in range(0, len(path), 6):
        cols = st.columns(6)
        for col, oid in zip(cols, path[i:i + 6]):
            r = df.loc[oid]
            col.image(r["masked_path"],
                      caption=f"id {int(r['id'])} | {r['drone_type']} | "
                              f"cluster {int(r['cluster'])}",
                      width="stretch")


def charts_tab(view):
    for col in ["size", "color", "position", "drone_type"]:
        counts = view[col].value_counts()
        st.plotly_chart(px.bar(x=counts.index.astype(str), y=counts.values,
                               title=f"count by {col}"), key=f"chart_{col}")
    heat = pd.crosstab(view["cluster"].astype(str), view["size"])
    st.plotly_chart(px.imshow(heat, color_continuous_scale="Blues",
                              aspect="auto", title="cluster x size"),
                    key="chart_heat")


def edit_tab(df, selected):
    if not selected:
        st.write("Select objects on the map first.")
        return
    edit_df = df[df["id"].isin(selected)]
    st.write(f"editing {len(edit_df)} selected objects")
    column = st.selectbox("column", ["drone_type", "position", "color"], key="edit_col")
    value = st.selectbox("new value", COLUMN_VALUES[column], key="edit_val")
    if st.button("Save correction", key="edit_save"):
        new = not os.path.exists(CORRECTIONS_PATH)
        with open(CORRECTIONS_PATH, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["id", "column", "value"])
            for oid in edit_df["id"]:
                w.writerow([int(oid), column, value])
        st.cache_data.clear()
        st.rerun()


def main():
    st.set_page_config(layout="wide")
    st.title("Drone Dataset Explorer")

    df = load_objects()
    emb = load_embeddings()
    (sel, b_range, s_range, color_by, anchor, threshold, mode,
     only_outliers, only_bridges) = sidebar(df)
    view = apply_filters(df, sel, b_range, s_range)

    selected = st.session_state.get("selected", [])
    view, n_inside = apply_radius(view, df, emb, anchor, threshold, mode, selected)

    bridges = set(compute_bridges(emb, df["cluster"].values))
    if only_outliers:
        view = view[view["cluster"] == -1]
    if only_bridges:
        view = view[view.index.isin(bridges)]

    st.write(f"shown: {len(view)} / {len(df)} | "
             f"clusters: {view['cluster'].nunique()} | "
             f"outliers: {int((view['cluster'] == -1).sum())}")
    if anchor == "current selection" and not selected:
        st.info("Radius anchor is 'current selection' but nothing is selected; "
                "radius filter skipped.")
    if n_inside is not None:
        st.write(f"{n_inside} objects are inside the radius")

    fig = scatter_fig(view, color_by)
    event = st.plotly_chart(fig, on_select="rerun", key="map",
                            selection_mode=("points", "box", "lasso"))
    ids = [int(p["customdata"][0]) for p in event.selection.points]
    if ids:
        st.session_state["selected"] = ids

    c1, c2 = st.columns([1, 4])
    with c1:
        if st.button("Clear selection"):
            st.session_state["selected"] = []
    with c2:
        st.download_button("Download shown CSV",
                           data=view.to_csv(index=False).encode(),
                           file_name="shown_objects.csv", mime="text/csv",
                           key="download_csv")

    st.write(f"selected: {len(selected)} objects")

    tab_gallery, tab_charts, tab_path, tab_edit = st.tabs(
        ["Gallery", "Charts", "Path", "Edit"])
    with tab_gallery:
        gallery_df = df[df["id"].isin(selected)] if selected else view
        gallery(gallery_df, emb, selected if selected else None)
    with tab_charts:
        charts_tab(view)
    with tab_path:
        path_tab(df, emb)
    with tab_edit:
        edit_tab(df, selected)


if __name__ == "__main__":
    main()