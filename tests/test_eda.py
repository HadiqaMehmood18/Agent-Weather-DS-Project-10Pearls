import numpy as np
import pandas as pd
import pytest

from src import eda
from src.store import get_store


def _frame(n=24 * 120):
    """Synthetic feature table with the columns EDA needs (a daily cycle peaking at 09:00 UTC for temperature)."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-07-01", periods=n, freq="h", name="ts")
    h = idx.hour.to_numpy()
    df = pd.DataFrame(index=idx)
    df["us_aqi"] = 120 + 40 * np.cos(2 * np.pi * (h - 8) / 24) + rng.normal(0, 15, n)
    df["temperature"] = 25 + 6 * np.cos(2 * np.pi * (h - 9) / 24) + rng.normal(0, 1, n)
    df["precip_mm"] = np.where(rng.random(n) < 0.05, rng.gamma(2, 2, n), 0.0)
    df["humidity"] = np.clip(60 + rng.normal(0, 10, n), 5, 100)
    df["uv_index"] = np.clip(9 * np.sin(np.pi * (h - 6) / 12), 0, None)
    df["wind_speed"] = np.abs(12 + rng.normal(0, 4, n))
    df["wind_dir"] = rng.uniform(0, 360, n)
    for c in eda.POLLUTANTS:
        df[c] = rng.uniform(1, 100, n)
    df["n_imputed"] = (rng.random(n) < 0.05).astype(int)
    return df.reset_index()


def test_eda_writes_figures_summary_and_facts(tmp_path):
    get_store().write("weather_features", _frame(), pk=["ts"])
    eda.run(tmp_path)
    names = {p.name for p in (tmp_path / "figures").glob("*.png")}
    expected = {f"eda_{c}.png" for c in eda.METRICS} | {
        "eda_correlation.png", "eda_wind_rose.png", "eda_aqi_categories.png",
        "eda_aqi_hour_month.png", "eda_missingness.png", "eda_aqi_vs_weather.png"}
    assert expected <= names
    summary = pd.read_csv(tmp_path / "eda_summary.csv")
    assert list(summary["metric"]) == list(eda.METRICS)
    assert summary.loc[summary["metric"] == "temperature", "peak_hour_utc"].iloc[0] == 9
    facts = (tmp_path / "eda_facts.md").read_text(encoding="utf-8")
    assert "Air Quality Index" in facts and "Strongest Spearman correlations" in facts


def test_eda_stops_with_a_clear_message_when_the_store_is_empty(tmp_path):
    with pytest.raises(SystemExit, match="run the backfill first"):
        eda.run(tmp_path)


def test_imputed_hours_are_excluded_from_the_statistics_by_default(tmp_path):
    df = _frame()
    df["n_imputed"] = 0
    df.loc[100:299, "n_imputed"] = 1
    df.loc[100:299, "us_aqi"] = 999.0                      # a fake plateau, like a long outage filled with a constant
    get_store().write("weather_features", df, pk=["ts"])
    eda.run(tmp_path / "clean")
    eda.run(tmp_path / "all", keep_imputed=True)
    clean = pd.read_csv(tmp_path / "clean" / "eda_summary.csv").set_index("metric")
    everything = pd.read_csv(tmp_path / "all" / "eda_summary.csv").set_index("metric")
    assert clean.loc["us_aqi", "max"] < 999 and everything.loc["us_aqi", "max"] == 999
    assert clean.loc["us_aqi", "n"] == len(df) - 200