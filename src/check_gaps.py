"""Find out where the weather and air-quality APIs return gaps.

    python -m src.check_gaps --start 2026-08-20 --end 2026-10-10

Every API is queried separately (ERA5 archive, forecast API, CAMS air quality), so you can see which one has
empty hours. Only a few API calls are made; nothing is written to the feature store.
"""
import argparse
from datetime import timedelta

import pandas as pd

from . import config as C
from . import ingest


def _show(name, df, start, end):
    expected = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    absent = expected.difference(pd.DatetimeIndex(df["ts"]))
    print(f"\n{name}: {len(df)} rows returned, {len(expected)} expected, {len(absent)} timestamps absent")
    complete = len(absent) == 0
    for c in df.columns.drop("ts"):
        empty = df.loc[df[c].isna(), "ts"]
        if len(empty):
            complete = False
            print(f"  {c:12s} {len(empty):5d} empty hours, first {empty.min()}, last {empty.max()}")
    if complete:
        print("  complete: no empty hours")


def main():
    ap = argparse.ArgumentParser(description="Show gaps returned by each API.")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--cut-days", type=int, default=ingest.ARCHIVE_DELAY_DAYS,
                    help="use the ERA5 archive for dates older than this many days (default: same as the pipeline)")
    a = ap.parse_args()
    start, end = pd.Timestamp(a.start).date(), pd.Timestamp(a.end).date()
    cut = pd.Timestamp.now("UTC").date() - timedelta(days=a.cut_days)
    base = {"latitude": C.LAT, "longitude": C.LON, "timezone": "UTC"}

    def weather(url, s, e, extra=None):
        params = {**base, "hourly": ",".join(ingest.W_VARS), "start_date": s.isoformat(), "end_date": e.isoformat(),
                  **(extra or {})}
        return ingest._hourly(url, params, ingest.W_VARS)

    print(f"city {C.CITY}; the archive (ERA5) is used up to {cut}, the forecast API after that")
    if start <= cut:
        e = min(end, cut)
        _show("weather: archive API (ERA5)", weather(ingest.OM_ARCHIVE, start, e), start, e)
    if end > cut:
        s = max(start, cut + timedelta(days=1))
        _show("weather: forecast API", weather(ingest.OM_WEATHER, s, end, {"wind_speed_unit": "kmh"}), s, end)
    aq = ingest._hourly(ingest.OM_AQ, {**base, "hourly": ",".join(ingest.AQ_VARS), "start_date": start.isoformat(),
                                       "end_date": end.isoformat()}, ingest.AQ_VARS)
    _show("air quality API (CAMS)", aq, start, end)


if __name__ == "__main__":
    main()