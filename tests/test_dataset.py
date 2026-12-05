import numpy as np
import pandas as pd

from src import config as C
from src.dataset import add_targets, build_dataset, load_features, mark_usable, target_columns
from src.features import feature_columns
from src.store import get_store


def _frame(n=400, seed=0):
    """A small hourly feature table: the 9 target columns, n_imputed and two ordinary feature columns."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ts": pd.date_range("2026-10-01", periods=n, freq="h")})
    for t in C.TARGETS:
        df[t] = rng.normal(size=n)
    df["n_imputed"] = 0
    df["us_aqi_lag24"] = rng.normal(size=n)
    df["hour_sin"] = np.sin(2 * np.pi * df["ts"].dt.hour / 24)
    return df


def _prepare(frame):
    """Targets and usable flag for an in-memory table (what build_dataset does after reading the store)."""
    return mark_usable(add_targets(frame))


def test_target_is_the_observation_24_hours_later_and_the_newest_24_rows_have_none():
    df = add_targets(_frame())
    k = 100
    assert df["y_us_aqi"].iloc[k] == df["us_aqi"].iloc[k + 24]
    assert df["y_wind_sin"].iloc[k] == df["wind_sin"].iloc[k + 24]
    assert df[target_columns()].iloc[-24:].isna().all().all()
    assert df[target_columns()].iloc[:-24].notna().all().all()
    assert len(target_columns()) == 9


def test_targets_never_appear_among_the_model_inputs():
    df = _prepare(_frame())
    cols = feature_columns(df)
    assert not any(c.startswith("y_") for c in cols)
    assert not {"usable", "n_imputed", "ts", "wind_dir"} & set(cols)
    assert {"us_aqi", "us_aqi_lag24", "hour_sin"} <= set(cols)


def test_hours_near_imputed_values_are_not_usable():
    frame = _frame()
    frame.loc[200, "n_imputed"] = 2
    df = _prepare(frame)
    usable = df["usable"].to_numpy()
    assert not usable[200 - 24: 200 + 25].any()                 # +-24 h around the imputed hour
    assert usable[200 - 25] and usable[200 + 25]                # but not beyond
    assert not usable[-24:].any()                               # newest 24 rows have no target
    assert usable[:175].all()


def test_load_features_fills_missing_hours_with_nan_rows_and_they_block_neighbours():
    frame = _frame().drop(index=150)                            # one hour never reached the store
    get_store().write("weather_features", frame, pk=["ts"])
    df = load_features()
    assert len(df) == 400 and (df["ts"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert df["us_aqi"].isna().sum() == 1 and df["n_imputed"].isna().sum() == 1
    marked = mark_usable(add_targets(df))
    assert not marked["usable"].to_numpy()[150 - 24: 150 + 25].any()


def test_build_dataset_reads_the_store():
    get_store().write("weather_features", _frame(), pk=["ts"])
    df = build_dataset()
    assert "usable" in df and df["usable"].sum() == 400 - 24