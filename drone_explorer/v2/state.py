"""Single owner of every st.session_state key.

Components never touch st.session_state directly — they go through the
accessors below, so the set of mutable keys is enumerable in one place.
Depends on: streamlit only.
"""
import streamlit as st


def ensure_defaults() -> None:
    """Idempotently create the app's state keys with their neutral values."""
    if "selected_ids" not in st.session_state:
        st.session_state.selected_ids = []
    if "gal_page" not in st.session_state:
        st.session_state.gal_page = 0
    if "map_view" not in st.session_state:
        st.session_state.map_view = {"x": None, "y": None}
    if "map_key_seed" not in st.session_state:
        st.session_state.map_key_seed = 0
    if "edit_batches" not in st.session_state:
        st.session_state.edit_batches = []  # LIFO stack of applied correction batches


# ---- selection ----

def get_selection() -> list:
    """Current selection (list of object ids)."""
    return list(st.session_state.selected_ids)


def set_selection(ids) -> None:
    """Replace the selection with `ids`."""
    st.session_state.selected_ids = list(ids)


def clear_selection() -> None:
    """Empty the selection AND bump the chart key seed so plotly rebuilds
    the widget and drops its client-side lasso/box outline (Streamlit
    cannot clear that otherwise)."""
    st.session_state.selected_ids = []
    st.session_state.map_key_seed += 1


# ---- map view / zoom ----

def get_view() -> dict:
    """Current map view: {"x": (lo, hi)|None, "y": (lo, hi)|None}."""
    return st.session_state.map_view


def set_view(x_range, y_range) -> None:
    """Set the map view ranges (None = autoscale)."""
    st.session_state.map_view = {"x": x_range, "y": y_range}


# ---- gallery paging ----

def get_page() -> int:
    """Current gallery page index (0-based)."""
    return int(st.session_state.gal_page)


def set_page(page: int) -> None:
    """Set the gallery page index."""
    st.session_state.gal_page = page


# ---- chart widget ----

def chart_key() -> str:
    """Key of the map plotly widget; changes when clear_selection bumps the
    seed, which force-rebuilds the widget and drops its client-side outline."""
    return f"map_{st.session_state.map_key_seed}"


# ---- edit undo stack ----

def push_edit_batch(batch: list) -> None:
    """Push an applied correction batch onto the undo stack."""
    st.session_state.edit_batches.append(list(batch))


def pop_edit_batch() -> list | None:
    """Pop the most recent batch (LIFO), or None when the stack is empty."""
    return st.session_state.edit_batches.pop() if st.session_state.edit_batches else None


def has_edit_batch() -> bool:
    """Whether an undoable batch exists."""
    return bool(st.session_state.edit_batches)