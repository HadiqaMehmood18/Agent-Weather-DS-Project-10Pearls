import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.dataset import add_targets, mark_usable
from src.evaluate import circular_errors, score_models, scores, time_split
from src.models import NaiveModel


def _dataset(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ts": pd.date_range("2026-05-01", periods=n, freq="h")})
    for t in C.TARGETS:
        df[t] = rng.normal(size=n)
    df["n_imputed"] = 0
    return mark_usable(add_targets(df))


def test_split_is_in_time_order_with_a_24_hour_gap_and_uses_usable_rows_only():
    df = _dataset()
    s = time_split(df)
    assert s["train"].max() + 24 < s["val"].min() and s["val"].max() + 24 < s["test"].min()
    assert len(set(s["train"]) & set(s["val"])) == 0 and len(set(s["val"]) & set(s["test"])) == 0
    for idx in s.values():
        assert df["usable"].to_numpy()[idx].all()
    n = int(df["usable"].sum())
    assert abs(len(s["train"]) / n - 0.70) < 0.01
    assert abs(len(s["val"]) / n - 0.15) < 0.03 and abs(len(s["test"]) / n - 0.15) < 0.03


def test_split_skips_unusable_rows_but_keeps_the_gap_in_hours():
    frame = _dataset()
    frame.loc[500, "n_imputed"] = 3
    df = mark_usable(frame.drop(columns="usable"))
    s = time_split(df)
    for idx in s.values():
        assert not np.isin(idx, np.arange(476, 525)).any()
    assert s["train"].max() + 24 < s["val"].min()


def test_split_refuses_a_tiny_dataset():
    with pytest.raises(SystemExit):
        time_split(_dataset(n=60))


def test_scores_known_values():
    s = scores([1, 2, 3], [1, 2, 5])
    assert np.isclose(s["rmse"], np.sqrt(4 / 3)) and np.isclose(s["mae"], 2 / 3) and np.isclose(s["r2"], -1.0)
    perfect = scores([1, 2, 3], [1, 2, 3])
    assert perfect["rmse"] == 0 and perfect["r2"] == 1
    assert np.isnan(scores([2, 2, 2], [1, 2, 3])["r2"])              # R2 undefined for a constant target
    assert np.isnan(scores([1.0, np.nan], [1.0, 2.0])["rmse"])       # fewer than two valid pairs


def test_circular_errors_wrap_around_north():
    a, b = np.deg2rad(350), np.deg2rad(10)
    e = circular_errors(np.sin(a), np.cos(a), np.sin(b), np.cos(b))
    assert np.isclose(e, 20.0)
    assert np.isclose(circular_errors(np.sin(0.0), np.cos(0.0), np.sin(np.pi), np.cos(np.pi)), 180.0)


def test_naive_baseline_predicts_the_current_value():
    df = _dataset()
    idx = np.array([10, 20, 30])
    assert np.array_equal(NaiveModel("temperature").predict(df, idx), df["temperature"].to_numpy()[idx])


def test_naive_baseline_is_perfect_on_a_constant_series_and_scored_for_all_targets_plus_wind_dir():
    df = _dataset()
    for t in C.TARGETS:
        df[t] = 5.0 if t not in ("wind_sin", "wind_cos") else (0.6 if t == "wind_sin" else 0.8)
    df = mark_usable(add_targets(df.drop(columns="usable")))
    table = score_models({t: NaiveModel(t) for t in C.TARGETS}, df, time_split(df)["val"])
    assert list(table["target"]) == C.TARGETS + ["wind_dir"]
    assert (table["rmse"].abs() < 1e-9).all()