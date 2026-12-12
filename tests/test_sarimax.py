import numpy as np
import pandas as pd

from src.evaluate import scores
from src.models import NaiveModel, SarimaxModel


def _series(n=900, seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(n) % 24
    y = 25 + 6 * np.cos(2 * np.pi * (h - 9) / 24) + rng.normal(0, 0.8, n)
    df = pd.DataFrame({"temperature": y, "precip_mm": np.zeros(n)})
    df["y_temperature"], df["y_precip_mm"] = df["temperature"].shift(-24), df["precip_mm"].shift(-24)
    return df


def test_sarimax_fits_a_daily_cycle_and_forecasts_24_hours_ahead():
    df = _series()
    m = SarimaxModel("temperature").fit(df, np.arange(600))
    assert m.params is not None and np.isfinite(m.params).all()
    idx = np.arange(650, 850, 4)
    y = df["y_temperature"].to_numpy()[idx]
    sarimax = scores(y, m.predict(df, idx))
    naive = scores(y, NaiveModel("temperature").predict(df, idx))
    assert np.isfinite(sarimax["rmse"]) and sarimax["r2"] > 0.8
    assert sarimax["rmse"] < 1.5 * naive["rmse"]


def test_sarimax_uses_persistence_for_a_degenerate_series_and_for_short_history():
    df = _series()
    m = SarimaxModel("precip_mm").fit(df, np.arange(600))               # all zeros: nothing to fit
    assert m.predict(df, np.array([700, 701])).tolist() == [0.0, 0.0]
    t = SarimaxModel("temperature").fit(df, np.arange(600))
    early = t.predict(df, np.array([10]))                               # fewer than 60 hours of history
    assert early[0] == df["temperature"].iloc[10]


def test_sarimax_predictions_are_clipped_to_valid_ranges():
    df = _series()
    df["humidity"] = 99.0 + np.random.default_rng(1).normal(0, 3, len(df))
    df["y_humidity"] = df["humidity"].shift(-24)
    m = SarimaxModel("humidity").fit(df, np.arange(600))
    assert (m.predict(df, np.arange(650, 700)) <= 100).all()