"""Tasks 8-13: Streamlit explorer app.

Filters (AND-combined) in the sidebar; map with selection; counts.
Later tasks add the radius tool, toggles, tabs, edit and download.
"""
import pandas as pd
import plotly.express as px
import streamlit as st


@st.cache_data
def load_objects():
    return pd.read_parquet("data/objects.parquet")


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
    return sel, b_range, s_range, color_by


def apply_filters(df, sel, b_range, s_range):
    view = df
    for col, chosen in sel.items():
        if chosen:
            view = view[view[col].astype(str).isin(chosen)]
    view = view[view["brightness"].between(b_range[0], b_range[1])]
    view = view[view["sharpness"].between(s_range[0], s_range[1])]
    return view


def main():
    st.set_page_config(layout="wide")
    st.title("Drone Dataset Explorer")

    df = load_objects()
    sel, b_range, s_range, color_by = sidebar(df)
    view = apply_filters(df, sel, b_range, s_range)

    st.write(f"shown: {len(view)} / {len(df)} | "
             f"clusters: {view['cluster'].nunique()} | "
             f"outliers: {int((view['cluster'] == -1).sum())}")

    fig = scatter_fig(view, color_by)
    event = st.plotly_chart(fig, on_select="rerun", key="map",
                            selection_mode=("points", "box", "lasso"))
    ids = [int(p["customdata"][0]) for p in event.selection.points]
    if ids:
        st.session_state["selected"] = ids

    if st.button("Clear selection"):
        st.session_state["selected"] = []

    selected = st.session_state.get("selected", [])
    st.write(f"selected: {len(selected)} objects")


if __name__ == "__main__":
    main()