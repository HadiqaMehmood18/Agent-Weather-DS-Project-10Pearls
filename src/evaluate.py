"""Time-based split and scores (RMSE, MAE, R2)."""
import numpy as np
import pandas as pd

from . import config as C

TRAIN_FRACTION, VAL_FRACTION = 0.70, 0.15            # the rest (15 %) is the test set


def time_split(df, train=TRAIN_FRACTION, val=VAL_FRACTION, gap=C.HORIZON):
    """Split the usable rows in time order: train | gap | validation | gap | test.
    df must be on a complete hourly grid, so row positions are hours. The 24 h gap keeps the targets of the last
    training origins (which look 24 h ahead) away from the inputs of the first validation origins."""
    usable = np.flatnonzero(df["usable"].to_numpy())
    n = len(usable)
    if n < 100:
        raise SystemExit(f"only {n} usable rows: run the backfill first")
    train_end = usable[int(n * train) - 1]
    val_end = usable[int(n * (train + val)) - 1]
    return {"train": usable[usable <= train_end],
            "val": usable[(usable > train_end + gap) & (usable <= val_end)],
            "test": usable[usable > val_end + gap]}


def split_summary(df, split):
    lines = []
    for name, idx in split.items():
        lines.append(f"{name:5s} {len(idx):5d} origins  {df['ts'].iloc[idx.min()]:%Y-%m-%d %H:%M} to "
                     f"{df['ts'].iloc[idx.max()]:%Y-%m-%d %H:%M}")
    return "\n".join(lines)


def scores(y, p):
    """RMSE, MAE and R2 of predictions p against targets y (pairs with NaN are ignored)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) < 2:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan}


def circular_errors(y_sin, y_cos, p_sin, p_cos):
    """Angle between the true and the predicted wind direction in degrees (0 to 180); 350 and 10 degrees are 20 apart."""
    a, b = np.arctan2(y_sin, y_cos), np.arctan2(p_sin, p_cos)
    d = np.abs((np.rad2deg(a - b) + 180) % 360 - 180)
    return d[~np.isnan(d)]


def score_models(models, df, idx):
    """models: {target: model}. One row per target, plus wind_dir (circular error in degrees, from sin/cos)."""
    rows, preds = [], {}
    for t in C.TARGETS:
        preds[t] = models[t].predict(df, idx)
        rows.append({"target": t, **scores(df["y_" + t].to_numpy(float)[idx], preds[t])})
    e = circular_errors(df["y_wind_sin"].to_numpy(float)[idx], df["y_wind_cos"].to_numpy(float)[idx],
                        preds["wind_sin"], preds["wind_cos"])
    rows.append({"target": "wind_dir", "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(e.mean()), "r2": np.nan})
    return pd.DataFrame(rows)