"""Dataset schema discovery: what the table has and what each column can drive.

Pure (pandas only). The app treats the drone attribute vocabulary as one
possible schema: filters, charts, overview and edit adapt to whatever columns
the table actually has. Depends on: pandas.
"""
from __future__ import annotations

import pandas as pd
from pandas.api import types as _ptypes

# The map contract: every dataset must provide these (the pipeline writes them).
REQUIRED_COLS = ("id", "cluster", "x", "y")

# Numeric columns offered as range filters when present.
NUMERIC_FILTER_COLS = ("brightness", "sharpness", "area_frac")

MAX_CATEGORICAL_UNIQUE = 30  # above this a column is not a useful multiselect


def _is_label_col(s: pd.Series) -> bool:
    """String / categorical dtype (covers pandas' `str` and `object` defaults)."""
    return (_ptypes.is_string_dtype(s) or s.dtype == object
            or isinstance(s.dtype, pd.CategoricalDtype))


def categorical_columns(df: pd.DataFrame,
                        max_unique: int = MAX_CATEGORICAL_UNIQUE) -> list:
    """Multiselect-able columns: `cluster` plus label columns with at most
    max_unique distinct values. Sorted for stable widget order."""
    cols = []
    for c in df.columns:
        if c in ("id", "excluded"):
            continue
        if c == "cluster":
            cols.append(c)
        elif _is_label_col(df[c]) and df[c].nunique(dropna=True) <= max_unique:
            cols.append(c)
    return sorted(cols)


def numeric_filter_columns(df: pd.DataFrame) -> list:
    """The numeric filter columns present in df, in filter order."""
    return [c for c in NUMERIC_FILTER_COLS if c in df.columns]