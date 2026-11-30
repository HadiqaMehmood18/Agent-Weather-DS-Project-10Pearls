from datetime import timedelta

import numpy as np
import pandas as pd

from src import ingest


def fake_get(url, params, tries=5):
    ts = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
    h = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in ts]}
    for k in params["hourly"].split(","):
        h[k] = list(np.ones(len(ts)))
    return {"hourly": h}


def _today():
    return pd.Timestamp.now("UTC").date()


def test_old_dates_use_the_archive_and_the_last_week_the_forecast_api(monkeypatch):
    urls = []
    monkeypatch.setattr(ingest, "_get", lambda url, params, tries=5: (urls.append(url), fake_get(url, params))[1])
    df = ingest.fetch_open_meteo(_today() - timedelta(days=30), _today())
    assert ingest.OM_ARCHIVE in urls and ingest.OM_WEATHER in urls and ingest.OM_AQ in urls
    assert df["ts"].is_unique


def test_hourly_window_needs_no_archive_call(monkeypatch):
    urls = []
    monkeypatch.setattr(ingest, "_get", lambda url, params, tries=5: (urls.append(url), fake_get(url, params))[1])
    ingest.fetch_open_meteo(_today() - timedelta(days=6), _today())          # the window of the hourly job
    assert ingest.OM_ARCHIVE not in urls and len(urls) == 2                  # forecast API + air quality only