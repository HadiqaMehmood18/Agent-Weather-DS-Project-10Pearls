"""Train the model families on the training period and compare them with the naive baseline.   python -m src.compare

Every model is fitted on the training origins only and scored on validation and test with the same rows (every
3rd origin, because SARIMAX is slow): RMSE, MAE, R2 and the skill against the naive baseline
(1 - RMSE / naive RMSE; positive = better than the baseline).

    python -m src.compare                              all models
    python -m src.compare --models ridge,sarimax       only some of them
"""
import argparse

import numpy as np
import pandas as pd

from . import config as C
from .dataset import build_dataset
from .evaluate import score_models, split_summary, time_split
from .features import feature_columns
from .models import LSTMModel, NaiveModel, SarimaxModel, SkModel

EVAL_STRIDE = 3
# With only seven months of data, calendar features can do nothing but recognise the training months;
# they cannot carry over to a new season, so the models do not get them.
SEASON_COLS = {"month", "dayofweek", "doy_sin", "doy_cos"}
ENGINEERED = ("_lag24", "_d1", "_d3", "_d6", "_ma", "_std24", "_sum")      # the LSTM reads the raw history itself


def model_features(df):
    return [c for c in feature_columns(df) if c not in SEASON_COLS]


def lstm_inputs(feats):
    return [c for c in feats if c != "hour" and not any(k in c for k in ENGINEERED)]


def model_factories(feats):
    """name -> function(target) returning an unfitted model."""
    lstm = LSTMModel(lstm_inputs(feats))                 # one network shared by all targets
    return {
        "ridge": lambda t: SkModel("ridge", t, feats),
        "ridge_delta": lambda t: SkModel("ridge", t, feats, delta=True),
        "random_forest": lambda t: SkModel("random_forest", t, feats),
        "random_forest_delta": lambda t: SkModel("random_forest", t, feats, delta=True, leaf=40),
        "sarimax": lambda t: SarimaxModel(t),
        "lstm": lambda t: lstm.for_target(t),
    }


def compare(df, split, factories, stride=EVAL_STRIDE):
    """Long table: model, split, target, rmse, mae, r2, skill_vs_naive (target wind_dir: degrees, no r2)."""
    models = {"naive_24h": {t: NaiveModel(t) for t in C.TARGETS}}
    for name, make in factories.items():
        print(f"training {name} ...", flush=True)
        models[name] = {t: make(t).fit(df, split["train"]) for t in C.TARGETS}
    parts = [score_models(m, df, split[s][::stride]).assign(model=name, split=s)
             for name, m in models.items() for s in ("val", "test")]
    table = pd.concat(parts, ignore_index=True)
    base = table.loc[table["model"] == "naive_24h", ["split", "target", "rmse"]].rename(columns={"rmse": "naive_rmse"})
    table = table.merge(base, on=["split", "target"])
    table["skill_vs_naive"] = np.where(table["naive_rmse"] > 0, 1 - table["rmse"] / table["naive_rmse"], np.nan)
    return table.drop(columns="naive_rmse")


def show(table):
    order = C.TARGETS + ["wind_dir"]
    models = list(dict.fromkeys(table["model"]))
    for split in ("val", "test"):
        t = table[table["split"] == split]
        print(f"\nRMSE on {split} (wind_dir in degrees):")
        print(t.pivot(index="target", columns="model", values="rmse").reindex(order)[models].round(3).to_string())
    print("\nSkill against the naive baseline on test, in % (+ = better than naive, - = worse):")
    t = table[(table["split"] == "test") & (table["model"] != "naive_24h")]
    print((100 * t.pivot(index="target", columns="model", values="skill_vs_naive")).reindex(order).round(1).to_string())
    v = table[(table["split"] == "val") & (table["model"] != "naive_24h")]
    best = v.loc[v.groupby("target")["rmse"].idxmin(), ["target", "model"]].set_index("target")["model"]
    print("\nBest model on validation per target:")
    print(best.reindex(order).to_string())


def main():
    ap = argparse.ArgumentParser(description="Compare the models with the naive baseline.")
    ap.add_argument("--models", help="comma-separated subset, e.g. ridge,sarimax (default: all)")
    args = ap.parse_args()
    df = build_dataset()
    split = time_split(df)
    print(split_summary(df, split))
    factories = model_factories(model_features(df))
    if args.models:
        wanted = [m.strip() for m in args.models.split(",")]
        unknown = set(wanted) - set(factories)
        if unknown:
            raise SystemExit(f"unknown model(s) {sorted(unknown)}; choose from {sorted(factories)}")
        factories = {m: factories[m] for m in wanted}
    table = compare(df, split, factories)
    out = C.ROOT / "reports" / "model_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    table.round(4).to_csv(out, index=False)
    show(table)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()