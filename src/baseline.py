"""Time-based split and the naive 24 h baseline.        python -m src.baseline

Prints the split, scores the persistence baseline (value from 24 h before the target time) on validation and
test, and writes reports/baseline_scores.csv and reports/figures/split.png.
"""
import pandas as pd

from . import config as C
from .dataset import build_dataset, target_columns
from .evaluate import score_models, split_summary, time_split
from .models import NaiveModel


def split_figure(df, split, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = df["ts"]
    colors = {"train": "#2F7FB8", "val": "#E8A33D", "test": "#C0392B"}
    fig, ax = plt.subplots(figsize=(12, 2.8))
    for name, idx in split.items():
        ax.axvspan(ts.iloc[idx.min()], ts.iloc[idx.max()], color=colors[name], alpha=0.8, label=f"{name} ({len(idx)} h)")
    ax.axvspan(ts.iloc[-C.HORIZON], ts.iloc[-1], color="grey", alpha=0.7, label="newest 24 h (forecast only)")
    excluded = ts[~df["usable"] & df[target_columns()].notna().all(axis=1)]
    if len(excluded):
        ax.plot(excluded, [0.5] * len(excluded), "|", color="black", label="excluded (imputed hours nearby)")
    ax.set(yticks=[], title="Time-based split: train | 24 h gap | validation | 24 h gap | test")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    df = build_dataset()
    split = time_split(df)
    print(f"{len(df)} hourly rows, {int(df['usable'].sum())} usable origins\n")
    print(split_summary(df, split))
    models = {t: NaiveModel(t) for t in C.TARGETS}
    table = pd.concat([score_models(models, df, split["val"]).assign(split="val"),
                       score_models(models, df, split["test"]).assign(split="test")], ignore_index=True)
    reports = C.ROOT / "reports"
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(reports / "baseline_scores.csv", index=False)
    split_figure(df, split, reports / "figures" / "split.png")
    wide = table.pivot(index="target", columns="split", values=["rmse", "mae", "r2"]).reindex(C.TARGETS + ["wind_dir"])
    wide = wide[[(m, s) for m in ("rmse", "mae", "r2") for s in ("val", "test")]]
    print("\nNaive 24 h baseline (wind_dir: degrees of angular error, no R2):")
    print(wide.round(3).to_string())
    print(f"\nwritten to {reports / 'baseline_scores.csv'} and {reports / 'figures' / 'split.png'}")


if __name__ == "__main__":
    main()