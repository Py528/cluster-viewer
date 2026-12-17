"""Tasks 8-13: Streamlit explorer app.

Task 8: map only. Later tasks add filters, radius tool, tabs, edit, download.
"""
import pandas as pd
import plotly.express as px
import streamlit as st


@st.cache_data
def load_objects():
    return pd.read_parquet("data/objects.parquet")


def main():
    st.set_page_config(layout="wide")
    st.title("Drone Dataset Explorer")

    df = load_objects()

    fig = px.scatter(df, x="x", y="y", color=df["cluster"].astype(str),
                     custom_data=["id"], render_mode="webgl",
                     hover_data=["category", "size", "color", "position", "cluster"])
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