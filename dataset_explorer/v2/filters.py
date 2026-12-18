"""Sidebar filters: widget collection (render) + pure masking (apply_filters).

Schema-driven: which categorical/numeric filters appear is discovered from the
table (v2.schema), so the app works with any attribute vocabulary — the drone
columns are just the schema this repo ships with. Known columns get friendly
labels; unknown ones fall back to a title-cased column name.

Depends on: constants, schema. streamlit is used only inside render().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from . import schema
from .config import cfg

# Friendly labels for the columns this repo's schema ships with; anything else
# is title-cased from the column name.
_LABELS = {
    "category": "Category", "drone_type": "Drone type", "position": "Position",
    "size": "Size", "color": "Color", "cluster": "Cluster",
    "brightness": "Brightness", "sharpness": "Sharpness",
}


def _label(col: str) -> str:
    """Friendly widget label: known column -> friendly name, else title-case."""
    return _LABELS.get(col, col.replace("_", " ").title())


@dataclass
class FilterSelections:
    """Current sidebar filter state: per-column multiselects, numeric ranges,
    and whether excluded objects are revealed."""
    categoricals: dict = field(default_factory=dict)  # column -> selected values
    numerics: dict = field(default_factory=dict)      # column -> (lo, hi)
    show_excluded: bool = False  # False = excluded objects hidden (default)


def _color_options(df_all: pd.DataFrame) -> list:
    """Configured color_by order for columns that exist, then any other
    discovered categorical column; always at least ['cluster']."""
    cats = schema.categorical_columns(df_all)
    ordered = [c for c in cfg().appearance.color_by if c in cats]
    ordered += [c for c in cats if c not in ordered]
    return ordered or ["cluster"]


def render(df_all: pd.DataFrame) -> tuple[FilterSelections, str]:
    """Draw the filter widgets; return (selections, color_by). Does not filter."""
    f = cfg().filters

    def _clamp(v, lo, hi):
        """Clamp v into [lo, hi]."""
        return max(lo, min(hi, v))

    with st.sidebar.expander("Filters", expanded=True):
        s = FilterSelections()
        for col in schema.categorical_columns(df_all):
            vals = sorted(df_all[col].dropna().unique().tolist(), key=str)
            s.categoricals[col] = st.multiselect(
                _label(col), vals,
                help="-1 marks noise / outliers" if col == "cluster" else None)
        if "brightness" in df_all.columns:
            s.numerics["brightness"] = st.slider(
                _label("brightness"), f.brightness_min, f.brightness_max,
                (_clamp(float(df_all["brightness"].min()), f.brightness_min,
                        f.brightness_max),
                 _clamp(float(df_all["brightness"].max()), f.brightness_min,
                        f.brightness_max)))
        if "sharpness" in df_all.columns:
            s.numerics["sharpness"] = st.slider(
                _label("sharpness"), 0.0, float(df_all["sharpness"].max()) or 1.0,
                (float(df_all["sharpness"].min()), float(df_all["sharpness"].max())))
        # area_frac = mask pixels / image pixels (the fraction of the image the
        # mask covers), on the 0..1 scale the YOLO detections are normalized to.
        # No denormalization to pixel counts. Defaults clamp into config bounds.
        if "area_frac" in df_all.columns:
            area_help = ("Fraction of the image covered by the mask: "
                         "mask pixels / image pixels (0-1).")
            a_lo = _clamp(round(float(df_all["area_frac"].min()), 5),
                          f.area_min, f.area_max)
            a_hi = _clamp(round(float(df_all["area_frac"].max()), 5),
                          f.area_min, f.area_max)
            s.numerics["area_frac"] = (
                st.number_input("Min area (mask px / image px)",
                                min_value=f.area_min, max_value=f.area_max,
                                step=f.area_step, format=f.area_format, value=a_lo,
                                help=area_help),
                st.number_input("Max area (mask px / image px)",
                                min_value=f.area_min, max_value=f.area_max,
                                step=f.area_step, format=f.area_format, value=a_hi,
                                help=area_help))
        s.show_excluded = st.toggle(
            "Show excluded", value=False,
            help="Excluded objects are hidden by default. Turn on to reveal "
                 "them (set 'excluded' in the Edit tab).")
    color_by = st.sidebar.selectbox("Color map by", _color_options(df_all))
    return s, color_by


def apply_filters(df_all: pd.DataFrame, s: FilterSelections) -> pd.DataFrame:
    """Pure: the rows of df_all passing every selection."""
    mask = pd.Series(True, index=df_all.index)
    for col, vals in s.categoricals.items():
        if vals and col in df_all.columns:
            mask &= df_all[col].isin(vals)
    for col, (lo, hi) in s.numerics.items():
        if col in df_all.columns:
            mask &= df_all[col].between(lo, hi)
    if not s.show_excluded and "excluded" in df_all.columns:
        mask &= df_all["excluded"].astype(str) != "yes"
    return df_all[mask].copy()