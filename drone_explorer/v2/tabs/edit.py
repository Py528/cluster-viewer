"""Edit tab: persist label corrections for selected objects.

Depends on: constants.
"""
from __future__ import annotations

import csv

import pandas as pd
import streamlit as st

from ..constants import CORRECTIONS_CSV, EDITABLE_COLS


def render(df_all: pd.DataFrame, selected_ids: list) -> None:
    sel_count = len(selected_ids)
    if sel_count == 0:
        st.info("Select one or more objects on the map (point, box or lasso), "
                "then correct their labels here.")
    else:
        st.caption(f"{sel_count} object(s) selected.")
        ecol1, ecol2 = st.columns(2)
        target_id = ecol1.selectbox("Object", selected_ids,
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
                if new_file:  # header on first write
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
    st.caption(f"{max(n_corr - 1, 0)} correction(s) saved in "
               f"{CORRECTIONS_CSV} (id-keyed; clear the file when the dataset "
               "changes).")