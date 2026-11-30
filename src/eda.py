"""Exploratory data analysis of the six metrics (issue #8).      python -m src.eda

Reads `weather_features` from the feature store and writes
  reports/figures/*.png    one overview figure per metric + shared figures
  reports/eda_summary.csv  one row per metric with the key statistics
  reports/eda_facts.md     the same numbers as readable text (use them to write your own findings)
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates

matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .store import get_store, to_naive_utc

METRICS = {                                # column: (label, unit)
    "us_aqi": ("Air Quality Index", "US AQI"),
    "temperature": ("Temperature", "°C"),
    "precip_mm": ("Precipitation", "mm/h"),
    "humidity": ("Humidity", "%"),
    "uv_index": ("UV index", "index"),
    "wind_speed": ("Wind speed", "km/h"),
}
POLLUTANTS = ["pm2_5", "pm10", "ozone", "no2", "so2", "co"]
HAZARD = {                                 # same idea as the Alert agent's lowest alert level
    "us_aqi": lambda s: s >= 101,
    "temperature": lambda s: (s >= 35) | (s <= 2),
    "precip_mm": lambda s: s >= 7.6,
    "humidity": lambda s: s <= 15,
    "uv_index": lambda s: s >= 8,
    "wind_speed": lambda s: s >= 40,
}
AQI_BINS = [-1, 50, 100, 150, 200, 300, 1e9]
AQI_NAMES = ["Good", "Moderate", "Unhealthy (sensitive)", "Unhealthy", "Very unhealthy", "Hazardous"]
INK, BLUE, GREY = "#12324A", "#2F7FB8", "#9DB4C8"


OBS_COLS = list(METRICS) + POLLUTANTS + ["wind_dir"]


def load_data(keep_imputed=False):
    """Hourly features indexed by time. By default every observation of an hour that had imputed fields is
    blanked (NaN), so the statistics describe real observations only and a long outage is not drawn as data."""
    store = get_store()
    print(f"reading from {type(store).__name__}")
    df = store.read("weather_features")
    if df.empty:
        raise SystemExit("weather_features is empty: run the backfill first (python -m src.ingest --start 2026-05-01)")
    df["ts"] = to_naive_utc(df["ts"])
    df = df.drop_duplicates("ts").sort_values("ts").set_index("ts")
    if not keep_imputed:
        df.loc[df["n_imputed"] > 0, OBS_COLS] = np.nan
    return df


# ------------------------------------------------------------------ statistics
def adf_pvalue(s):
    """Augmented Dickey-Fuller test; a small p-value (< 0.05) suggests the series is stationary."""
    try:
        from statsmodels.tsa.stattools import adfuller
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(adfuller(s.dropna().iloc[-3000:], autolag="AIC")[1])
    except Exception:
        return float("nan")


def describe(df, col):
    s = df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    hourly, monthly = s.groupby(s.index.hour).mean(), s.groupby(s.index.month).mean()
    return {
        "metric": col, "n": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(),
        "p5": s.quantile(0.05), "median": s.median(), "p95": s.quantile(0.95), "max": s.max(),
        "skew": s.skew(), "kurtosis": s.kurt(),
        "outliers_pct_iqr": 100 * float(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean()),
        "zero_pct": 100 * float((s == 0).mean()),
        "autocorr_lag1": s.autocorr(1), "autocorr_lag24": s.autocorr(24), "adf_p": adf_pvalue(s),
        "peak_hour_utc": int(hourly.idxmax()), "trough_hour_utc": int(hourly.idxmin()),
        "daily_swing": hourly.max() - hourly.min(), "monthly_swing": monthly.max() - monthly.min(),
        "hazard_hours_pct": 100 * float(HAZARD[col](s).mean()),
    }


# ------------------------------------------------------------------ figures
def metric_figure(df, col, path):
    label, unit = METRICS[col]
    s = df[col]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = ax.ravel()
    ax[0].plot(s.index, s, lw=0.4, color=GREY)
    ax[0].plot(s.rolling(24 * 7, min_periods=24).mean(), lw=1.6, color=INK, label="7-day mean")
    ax[0].set(title=f"{label}: hourly series", ylabel=unit)
    imputed = (df["n_imputed"] > 0).to_numpy()
    if imputed.any():                                     # red band = hours with imputed values
        ax[0].fill_between(s.index, 0, 1, where=imputed, transform=ax[0].get_xaxis_transform(),
                           color="red", alpha=0.12, label="imputed hours")
    locator = mdates.AutoDateLocator(maxticks=7)
    ax[0].xaxis.set_major_locator(locator)
    ax[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax[0].legend()
    ax[1].hist(s.dropna(), bins=60, color=BLUE)
    if col == "precip_mm":
        ax[1].set_yscale("log")                           # mostly zeros: log scale shows the tail
    ax[1].set(title="Distribution", xlabel=unit, ylabel="hours")
    g = s.groupby(s.index.hour)
    ax[2].plot(g.mean().index, g.mean(), marker="o", color=INK)
    ax[2].fill_between(g.mean().index, g.quantile(0.25), g.quantile(0.75), alpha=0.25, color=BLUE)
    ax[2].set(title="Mean by hour of day (UTC), IQR band", xlabel="hour", ylabel=unit)
    months = sorted(s.dropna().index.month.unique())
    if col == "precip_mm":                                # almost all zeros: a box plot would be empty
        wet = [100 * float((s[s.index.month == m].dropna() >= 0.1).mean()) for m in months]
        ax[3].bar(range(1, len(months) + 1), wet, color=BLUE)
        ax[3].set(title="Share of wet hours (>= 0.1 mm) by month", xlabel="month", ylabel="% of hours")
    else:
        ax[3].boxplot([s[s.index.month == m].dropna() for m in months], showfliers=False)
        ax[3].set(title="By month (no outliers drawn)", xlabel="month", ylabel=unit)
    ax[3].set_xticks(range(1, len(months) + 1))
    ax[3].set_xticklabels(months)
    lags = range(1, 73)
    ax[4].bar(list(lags), [s.autocorr(k) for k in lags], color=BLUE)
    ax[4].axvline(24, color="red", lw=0.8, ls="--")
    ax[4].set(title="Autocorrelation (dashed = 24 h)", xlabel="lag (hours)", ylim=(-1, 1))
    d = pd.concat([s, s.shift(-24)], axis=1, keys=["now", "plus24"]).dropna()
    ax[5].hexbin(d["now"], d["plus24"], gridsize=40, mincnt=1, bins="log", cmap="Blues")
    ax[5].set(title=f"Now vs +24 h (r = {d['now'].corr(d['plus24']):.2f})", xlabel=f"now ({unit})", ylabel="in 24 h")
    fig.suptitle(f"{label} ({C.CITY})", fontsize=14, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def correlation_figure(df, path):
    cols = [c for c in list(METRICS) + POLLUTANTS if c in df]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation: six metrics and pollutants")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return corr


def wind_rose_figure(df, path):
    wd = df["wind_dir"].dropna().to_numpy()
    sector = (((wd + 11.25) % 360) // 22.5).astype(int)           # 16 compass sectors, 0 = north
    share = 100 * np.bincount(sector, minlength=16) / len(sector)
    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(np.deg2rad(np.arange(16) * 22.5), share, width=np.deg2rad(22.5) * 0.9, color=BLUE, edgecolor="white")
    ax.set_title("Wind rose: share of hours by wind direction (%)", pad=18)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def aqi_figures(df, cat_path, hm_path):
    cat = pd.cut(df["us_aqi"], AQI_BINS, labels=AQI_NAMES)
    share = 100 * cat.value_counts(normalize=True).reindex(AQI_NAMES)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(AQI_NAMES)), share.to_numpy(), color=BLUE)
    ax.set_xticks(range(len(AQI_NAMES)))
    ax.set_xticklabels(AQI_NAMES, rotation=20, ha="right")
    ax.set(title="Share of hours per US AQI category", ylabel="% of hours")
    fig.tight_layout()
    fig.savefig(cat_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    pivot = df.groupby([df.index.hour, df.index.month])["us_aqi"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(pivot, aspect="auto", cmap="YlOrRd", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set(title="Mean AQI by hour of day (UTC) and month", xlabel="month", ylabel="hour")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(hm_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def missingness_figure(df, path):
    share = 100 * df["n_imputed"].gt(0).groupby(df.index.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(p) for p in share.index], share.to_numpy(), color=BLUE)
    ax.set(title="Share of hours with at least one imputed field, by month", ylabel="% of hours")
    ax.set_ylim(0, max(5.0, float(share.max()) * 1.2))
    if share.max() == 0:
        ax.text(0.5, 0.5, "no imputed hours", transform=ax.transAxes, ha="center", va="center", fontsize=12)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def aqi_vs_weather_figure(df, path):
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for a, col in zip(ax, ["temperature", "humidity", "wind_speed", "precip_mm"]):
        d = df[["us_aqi", col]].dropna()
        a.hexbin(d[col], d["us_aqi"], gridsize=35, mincnt=1, bins="log", cmap="Blues")
        a.set(xlabel=f"{col} ({METRICS[col][1]})", ylabel="US AQI",
              title=f"AQI vs {col} (rho = {d['us_aqi'].corr(d[col], method='spearman'):.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ facts text
def _f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def facts_markdown(df, summary, corr):
    lines = [f"# EDA facts: {C.CITY}, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d} ({len(df)} hourly rows)", "",
             "Numbers generated by `python -m src.eda`. Write your interpretation in `reports/eda_findings.md`.", ""]
    for _, r in summary.iterrows():
        label, unit = METRICS[r["metric"]]
        stationary = "stationary" if r["adf_p"] < 0.05 else "not clearly stationary"
        lines += [
            f"## {label} (`{r['metric']}`, {unit})",
            f"- Mean {_f(r['mean'])} (median {_f(r['median'])}); 90% of hours lie between {_f(r['p5'])} and {_f(r['p95'])}; max {_f(r['max'])}.",
            f"- Skewness {_f(r['skew'], 2)}; {_f(r['outliers_pct_iqr'])}% IQR outliers; {_f(r['zero_pct'])}% exact zeros.",
            f"- Daily cycle: peak at {int(r['peak_hour_utc']):02d}:00 UTC, trough at {int(r['trough_hour_utc']):02d}:00 UTC, swing {_f(r['daily_swing'])}. "
            f"Swing of monthly means: {_f(r['monthly_swing'])}.",
            f"- Autocorrelation: lag 1 = {_f(r['autocorr_lag1'], 2)}, lag 24 = {_f(r['autocorr_lag24'], 2)}. "
            f"ADF p-value {_f(r['adf_p'], 4)} ({stationary} at 5%).",
            f"- Hours at alert level: {_f(r['hazard_hours_pct'])}%.", ""]
    if "us_aqi" in corr:
        c = corr["us_aqi"].drop("us_aqi").sort_values(key=abs, ascending=False).head(5)
        lines += ["## Strongest Spearman correlations with AQI"] + [f"- {k}: {v:.2f}" for k, v in c.items()] + [""]
    imputed = 100 * float(df["n_imputed"].gt(0).mean())
    lines += ["## Data quality", f"- {_f(imputed)}% of hours had at least one imputed field.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def run(out_dir=None, keep_imputed=False):
    root = Path(out_dir) if out_dir else C.ROOT / "reports"
    figs = root / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    df = load_data(keep_imputed)
    rows = []
    for col in METRICS:
        rows.append(describe(df, col))
        metric_figure(df, col, figs / f"eda_{col}.png")
    corr = correlation_figure(df, figs / "eda_correlation.png")
    wind_rose_figure(df, figs / "eda_wind_rose.png")
    aqi_figures(df, figs / "eda_aqi_categories.png", figs / "eda_aqi_hour_month.png")
    missingness_figure(df, figs / "eda_missingness.png")
    aqi_vs_weather_figure(df, figs / "eda_aqi_vs_weather.png")
    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(root / "eda_summary.csv", index=False)
    (root / "eda_facts.md").write_text(facts_markdown(df, summary, corr), encoding="utf-8")
    print(summary[["metric", "mean", "std", "p95", "skew", "autocorr_lag24", "adf_p", "peak_hour_utc",
                   "hazard_hours_pct"]].to_string(index=False))
    print(f"\n{len(list(figs.glob('*.png')))} figures, eda_summary.csv and eda_facts.md written to {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exploratory data analysis of the feature store data.")
    ap.add_argument("--out", help="output folder (default: reports/)")
    ap.add_argument("--keep-imputed", action="store_true", help="include hours with imputed values in the statistics")
    a = ap.parse_args()
    run(a.out, a.keep_imputed)