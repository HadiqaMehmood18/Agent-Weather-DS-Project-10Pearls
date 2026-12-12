import numpy as np
import pandas as pd

from src import config as C
from src.compare import compare
from src.dataset import add_targets, mark_usable
from src.evaluate import scores, time_split
from src.features import feature_columns
from src.models import NaiveModel, SkModel, clip


def _dataset(n=1500, seed=0, trend=False):
    """temperature 24 h ahead equals 3 * x1 now (a learnable signal); all other columns are noise. With trend=True
    us_aqi climbs steadily, so the end of the series lies outside the range seen in training."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ts": pd.date_range("2026-05-01", periods=n, freq="h")})
    for t in C.TARGETS:
        df[t] = rng.normal(size=n)
    df["x1"], df["x2"] = rng.normal(size=n), rng.normal(size=n)
    df["temperature"] = (3 * df["x1"].shift(24)).fillna(0.0)
    if trend:
        df["us_aqi"] = np.arange(n) * 0.1
    df["n_imputed"] = 0
    return mark_usable(add_targets(df))


def test_ridge_and_forest_learn_a_clear_signal_and_beat_the_naive_baseline():
    df = _dataset()
    s = time_split(df)
    feats = feature_columns(df)
    naive = scores(df["y_temperature"].to_numpy()[s["val"]], NaiveModel("temperature").predict(df, s["val"]))
    for kind, min_r2 in (("ridge", 0.99), ("random_forest", 0.4)):          # a forest needs more data to learn a line
        m = SkModel(kind, "temperature", feats, n_estimators=40).fit(df, s["train"])
        r = scores(df["y_temperature"].to_numpy()[s["val"]], m.predict(df, s["val"]))
        assert r["r2"] > min_r2 and r["rmse"] < naive["rmse"], (kind, r, naive)


def test_scaler_and_imputer_are_fitted_on_the_training_rows_only():
    df = _dataset()
    s = time_split(df)
    feats = feature_columns(df)
    m = SkModel("ridge", "us_aqi", feats).fit(df, s["train"])
    scaler = m.pipe.named_steps["standardscaler"]
    assert np.allclose(scaler.mean_, df.iloc[s["train"]][feats].mean().to_numpy())
    assert not np.allclose(scaler.mean_, df[feats].mean().to_numpy())          # whole-series mean would differ


def test_missing_feature_values_are_imputed_instead_of_crashing():
    df = _dataset()
    s = time_split(df)
    feats = feature_columns(df)
    df.loc[df.index[s["val"][:5]], "x1"] = np.nan
    m = SkModel("random_forest", "us_aqi", feats, n_estimators=20).fit(df, s["train"])
    assert np.isfinite(m.predict(df, s["val"])).all()


def test_predictions_are_clipped_to_valid_ranges():
    assert clip("rain_flag", np.array([-0.3, 0.4, 1.7])).tolist() == [0.0, 0.4, 1.0]
    assert clip("humidity", np.array([120.0])).tolist() == [100.0]
    assert clip("wind_speed", np.array([-2.0])).tolist() == [0.0]


def test_delta_forest_handles_levels_outside_the_training_range():
    df = _dataset(trend=True)
    s = time_split(df)
    feats = feature_columns(df)
    y = df["y_us_aqi"].to_numpy()[s["test"]]
    level = SkModel("random_forest", "us_aqi", feats, n_estimators=30).fit(df, s["train"])
    delta = SkModel("random_forest", "us_aqi", feats, delta=True, n_estimators=30).fit(df, s["train"])
    assert scores(y, level.predict(df, s["test"]))["rmse"] > 5          # cannot predict beyond the trained range
    assert scores(y, delta.predict(df, s["test"]))["rmse"] < 0.5        # predicts the +2.4 change instead
    assert delta.name == "random_forest_delta"


def test_compare_returns_every_model_target_and_split_with_skill():
    df = _dataset()
    s = time_split(df)
    feats = feature_columns(df)
    table = compare(df, s, {"ridge": lambda t: SkModel("ridge", t, feats)})
    assert set(table["model"]) == {"naive_24h", "ridge"} and set(table["split"]) == {"val", "test"}
    assert set(table["target"]) == set(C.TARGETS) | {"wind_dir"}
    naive = table[table["model"] == "naive_24h"]
    assert np.allclose(naive["skill_vs_naive"].dropna(), 0.0)
    r = table[(table["model"] == "ridge") & (table["target"] == "temperature") & (table["split"] == "val")]
    assert r["skill_vs_naive"].iloc[0] > 0.5


def _noise_change_dataset(n=1600, seed=3):
    """temperature 24 h ahead = temperature now + pure noise: nothing to learn, persistence is the best forecast."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ts": pd.date_range("2026-05-01", periods=n, freq="h")})
    for t in C.TARGETS:
        df[t] = rng.normal(size=n)
    temp = rng.normal(20, 3, n)
    for i in range(24, n):
        temp[i] = temp[i - 24] + rng.normal(0, 1)
    df["temperature"] = temp
    df["x1"], df["x2"] = rng.normal(size=n), rng.normal(size=n)
    df["n_imputed"] = 0
    return mark_usable(add_targets(df))


def test_delta_models_shrink_towards_persistence_when_there_is_nothing_to_learn():
    df = _noise_change_dataset()
    s = time_split(df)
    feats = feature_columns(df)
    y = df["y_temperature"].to_numpy()[s["test"]]
    naive = scores(y, NaiveModel("temperature").predict(df, s["test"]))["rmse"]
    ridge = SkModel("ridge", "temperature", feats, delta=True).fit(df, s["train"])
    forest = SkModel("random_forest", "temperature", feats, delta=True, leaf=40, n_estimators=60).fit(df, s["train"])
    assert scores(y, ridge.predict(df, s["test"]))["rmse"] < 1.05 * naive
    assert scores(y, forest.predict(df, s["test"]))["rmse"] < 1.10 * naive
    assert ridge.pipe.named_steps["ridgecv"].alpha_ >= 1000            # the cross-validation chose a heavy penalty


def test_ridge_delta_still_learns_a_real_change():
    df = _dataset()
    s = time_split(df)
    feats = feature_columns(df)
    m = SkModel("ridge", "temperature", feats, delta=True).fit(df, s["train"])
    y = df["y_temperature"].to_numpy()[s["val"]]
    naive = scores(y, NaiveModel("temperature").predict(df, s["val"]))["rmse"]
    assert scores(y, m.predict(df, s["val"]))["rmse"] < 0.3 * naive