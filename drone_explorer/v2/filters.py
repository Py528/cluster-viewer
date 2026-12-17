"""Sidebar filters: widget collection (render) + pure masking (apply_filters).

Depends on: constants. streamlit is used only inside render().
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from .config import cfg


@dataclass
class FilterSelections:
    category: list = None
    drone_type: list = None
    position: list = None
    size: list = None
    color: list = None
    cluster: list = None
    brightness: tuple = None
    sharpness: tuple = None
    area: tuple = None
    show_excluded: bool = False  # False = excluded objects hidden (default)


def render(df_all: pd.DataFrame) -> tuple[FilterSelections, str]:
    """Draw the filter widgets; return (selections, color_by). Does not filter."""
    color_values = sorted(df_all["color"].dropna().unique().tolist())
    f = cfg().filters

    def _clamp(v, lo, hi):
        return max(lo, min(hi, v))

    with st.sidebar.expander("Filters", expanded=True):
        s = FilterSelections()
        s.category = st.multiselect("Category", sorted(df_all["category"].unique()))
        s.drone_type = st.multiselect("Drone type", sorted(df_all["drone_type"].unique()))
        s.position = st.multiselect("Position", sorted(df_all["position"].unique()))
        s.size = st.multiselect("Size", ["small", "medium", "large"])
        s.color = st.multiselect("Color", color_values)
        s.cluster = st.multiselect("Cluster", sorted(df_all["cluster"].unique()),
                                   help="-1 marks noise / outliers")
        s.brightness = st.slider(
            "Brightness", f.brightness_min, f.brightness_max,
            (_clamp(float(df_all["brightness"].min()), f.brightness_min, f.brightness_max),
             _clamp(float(df_all["brightness"].max()), f.brightness_min, f.brightness_max)))
        s.sharpness = st.slider(
            "Sharpness", 0.0, float(df_all["sharpness"].max()) or 1.0,
            (float(df_all["sharpness"].min()), float(df_all["sharpness"].max())))
        # area_frac = mask pixels / image pixels (the fraction of the image the
        # mask covers), on the 0..1 scale the YOLO detections are normalized to.
        # No denormalization to pixel counts. Defaults clamp into config bounds.
        area_help = ("Fraction of the image covered by the mask: "
                     "mask pixels / image pixels (0-1).")
        a_lo = _clamp(round(float(df_all["area_frac"].min()), 5), f.area_min, f.area_max)
        a_hi = _clamp(round(float(df_all["area_frac"].max()), 5), f.area_min, f.area_max)
        s.area = (st.number_input("Min area (mask px / image px)",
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
    color_by = st.sidebar.selectbox("Color map by", cfg().appearance.color_by)
    return s, color_by


def apply_filters(df_all: pd.DataFrame, s: FilterSelections) -> pd.DataFrame:
    """Pure: the rows of df_all passing every selection."""
    mask = pd.Series(True, index=df_all.index)
    if s.category:
        mask &= df_all["category"].isin(s.category)
    if s.drone_type:
        mask &= df_all["drone_type"].isin(s.drone_type)
    if s.position:
        mask &= df_all["position"].isin(s.position)
    if s.size:
        mask &= df_all["size"].isin(s.size)
    if s.color:
        mask &= df_all["color"].isin(s.color)
    if s.cluster:
        mask &= df_all["cluster"].isin(s.cluster)
    mask &= df_all["brightness"].between(*s.brightness)
    mask &= df_all["sharpness"].between(*s.sharpness)
    mask &= df_all["area_frac"].between(*s.area)
    if not s.show_excluded and "excluded" in df_all.columns:
        mask &= df_all["excluded"].astype(str) != "yes"
    return df_all[mask].copy()