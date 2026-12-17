"""Edit tab: batch label corrections.

Apply one correction to ALL selected objects or to a whole cluster, with an
explicit count + confirm button. Adds an "excluded" (yes/no) flag; excluded
objects are hidden from the views by default (toggle in the sidebar filters).
Undo reverts the last applied batch.

Depends on: constants, state.
"""
from __future__ import annotations

import csv

import pandas as pd
import streamlit as st

from .. import state
from ..constants import CORRECTIONS_CSV, EDITABLE_COLS

# Editable fields: the label columns plus the "excluded" yes/no flag.
_FIELDS = {**EDITABLE_COLS, "excluded": ["yes", "no"]}


def _targets(df_all: pd.DataFrame, selected_ids: list, scope: str,
             cluster) -> list:
    if scope == "selection":
        return [int(i) for i in selected_ids]
    return df_all.loc[df_all["cluster"] == cluster, "id"].astype(int).tolist()


def _append_corrections(rows: list) -> None:
    new_file = not CORRECTIONS_CSV.exists()
    CORRECTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with CORRECTIONS_CSV.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["id", "column", "value"])
        w.writerows(rows)


def _drop_last_lines(lines: list, k: int) -> list | None:
    """Remove the trailing k data lines. Returns None if that would leave only
    the header (caller should then delete the file)."""
    keep = len(lines) - k
    if keep <= 1:
        return None
    return lines[:keep]


def _undo_last_batch() -> int:
    """Remove the trailing rows of the most recent batch. Batches are appended
    in order and undone LIFO, so dropping the last k data lines is exact."""
    batch = state.pop_edit_batch()
    if batch is None or not CORRECTIONS_CSV.exists():
        return 0
    k = len(batch)
    lines = CORRECTIONS_CSV.read_text().splitlines()
    kept = _drop_last_lines(lines, k)
    if kept is None:
        CORRECTIONS_CSV.unlink()  # only the header (or nothing) remains
        return k
    CORRECTIONS_CSV.write_text("\n".join(kept) + "\n")
    return k


def _saved_count() -> int:
    if not CORRECTIONS_CSV.exists():
        return 0
    try:
        with CORRECTIONS_CSV.open() as fh:
            return max(sum(1 for _ in fh) - 1, 0)
    except Exception:
        return 0


def render(df_all: pd.DataFrame, selected_ids: list) -> None:
    state.ensure_defaults()
    scope = st.radio("Apply correction to", ["selection", "cluster"],
                     horizontal=True)
    cluster = None
    if scope == "selection":
        targets = _targets(df_all, selected_ids, "selection", None)
        if not targets:
            st.info("Select objects on the map (point, box or lasso), or switch "
                    "to 'cluster' to correct a whole cluster at once.")
    else:
        clusters = sorted(df_all["cluster"].unique().tolist())
        cluster = st.selectbox("Cluster", clusters,
                               format_func=lambda c: f"cluster {c}")
        targets = _targets(df_all, selected_ids, "cluster", cluster)

    n = len(targets)
    if n == 0:
        st.warning("No objects in scope — nothing to correct.")
        return
    st.caption(f"**{n}** object(s) in scope.")

    fcol, vcol = st.columns(2)
    field = fcol.selectbox("Field", list(_FIELDS))
    new_value = vcol.selectbox("New value", _FIELDS[field])
    if st.button(f"Apply to {n} object(s)", type="primary",
                 help="Writes one correction per in-scope object; undoable."):
        rows = [(t, field, new_value) for t in targets]
        _append_corrections(rows)
        state.push_edit_batch(rows)
        st.cache_data.clear()
        st.success(f"Applied {field} = {new_value} to {n} object(s).")

    if state.has_edit_batch():
        if st.button("Undo last batch",
                     help="Revert the most recent batch applied this session."):
            k = _undo_last_batch()
            st.cache_data.clear()
            st.success(f"Undid the last batch ({k} correction(s)).")
            st.rerun()

    st.caption(f"{_saved_count()} correction(s) saved in {CORRECTIONS_CSV} "
               "(id-keyed; clear the file when the dataset changes).")
