"""Supervised dataset: features at time t, targets = the observation 24 h later.

The feature store holds one row per hour. add_targets() shifts the observed values back by 24 rows, so the
row of hour t carries the target for hour t+24. The newest 24 rows have no target: they are used for
forecasting only. mark_usable() flags the rows that may be used for training and evaluation.
"""
import pandas as pd

from . import config as C
from .store import get_store, to_naive_utc


def target_columns():
    return ["y_" + t for t in C.TARGETS]


def load_features(store=None):
    """Read weather_features and put it on a gap-free hourly grid (a missing hour becomes a row of NaN)."""
    store = store or get_store()
    df = store.read("weather_features")
    if df.empty:
        raise SystemExit("weather_features is empty: run the backfill first (python -m src.ingest --start 2026-05-01)")
    df["ts"] = to_naive_utc(df["ts"])
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "ts"
    return df.reset_index()


def add_targets(df):
    """y_<target> = value of <target> HORIZON hours later (shift by -HORIZON rows on the hourly grid)."""
    out = df.copy()
    for t in C.TARGETS:
        out["y_" + t] = out[t].shift(-C.HORIZON)
    return out


def mark_usable(df):
    """usable = the row has all targets AND no imputed or missing hour within +-HORIZON hours.
    The window covers the 24 h of history behind the lag/rolling features and the target hour itself,
    so models are never trained or scored on filled-in data."""
    out = df.copy()
    bad = (out["n_imputed"].fillna(1) > 0).astype(float)           # a missing row (NaN) counts as bad
    near_bad = bad.rolling(2 * C.HORIZON + 1, center=True, min_periods=1).max() > 0
    has_targets = out[target_columns()].notna().all(axis=1)
    out["usable"] = (has_targets & ~near_bad).astype(bool)
    return out


def build_dataset(store=None):
    """Features + targets + usable flag on a complete hourly grid."""
    return mark_usable(add_targets(load_features(store)))