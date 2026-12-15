import pickle

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.dataset import add_targets, mark_usable
from src.evaluate import scores, time_split
from src.models import LSTMModel, LSTMView, make_windows


def test_make_windows_stacks_the_history_and_skips_origins_without_enough_of_it():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    w, ok = make_windows(X, [1, 3, 9], seq_len=4)
    assert ok.tolist() == [False, True, True] and w.shape == (2, 4, 2)
    assert w[0][0].tolist() == X[0].tolist() and w[0][-1].tolist() == X[3].tolist()
    none, ok2 = make_windows(X, [0, 1], seq_len=4)
    assert none.shape == (0, 4, 2) and not ok2.any()


def test_inputs_are_standardised_with_the_stored_statistics_and_missing_values_become_zero():
    m = LSTMModel(["a", "b"])
    m.mu, m.sd = np.array([1.0, 10.0], np.float32), np.array([2.0, 5.0], np.float32)
    df = pd.DataFrame({"a": [3.0, np.nan], "b": [20.0, 10.0]})
    assert m._scale(df).tolist() == [[1.0, 2.0], [0.0, 0.0]]


def test_the_network_predicts_changes_and_the_change_is_target_minus_current():
    m = LSTMModel(["x"], targets=["temperature"])
    df = pd.DataFrame({"temperature": [10.0, 12.0], "y_temperature": [11.5, np.nan]})
    change = m._change(df)
    assert change[0, 0] == 1.5 and np.isnan(change[1, 0])


def test_one_shared_network_is_trained_once_however_many_targets_ask_for_it(monkeypatch):
    calls = []

    def fake_fit(self, df, idx):
        calls.append(1)
        self.state = {"w": 1}
        return self

    monkeypatch.setattr(LSTMModel, "fit", fake_fit)
    lstm = LSTMModel(["x"])
    views = [lstm.for_target(t) for t in C.TARGETS]
    assert all(isinstance(v, LSTMView) for v in views)
    for v in views:
        assert v.fit(None, None) is v
    assert len(calls) == 1


def _trend_dataset(n=500):
    """temperature rises 2 degrees every 24 h, so the change to predict is a constant +2."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ts": pd.date_range("2026-05-01", periods=n, freq="h")})
    for t in C.TARGETS:
        df[t] = rng.normal(size=n)
    df["temperature"] = np.arange(n) * (2 / 24)
    df["x1"] = rng.normal(size=n)
    df["n_imputed"] = 0
    return mark_usable(add_targets(df))


def test_lstm_learns_a_constant_change_beyond_the_trained_range_and_survives_pickling():
    pytest.importorskip("torch")
    df = _trend_dataset()
    s = time_split(df)
    lstm = LSTMModel(["temperature", "x1"], hidden=8, epochs=25)
    view = lstm.for_target("temperature").fit(df, s["train"])
    y = df["y_temperature"].to_numpy()[s["test"]]
    p = view.predict(df, s["test"])
    assert np.isfinite(p).all() and scores(y, p)["rmse"] < 0.7          # test levels lie above everything seen in training
    again = pickle.loads(pickle.dumps(view))
    assert np.allclose(again.predict(df, s["test"]), p)


def test_lstm_gives_nan_for_origins_with_too_little_history():
    pytest.importorskip("torch")
    df = _trend_dataset()
    s = time_split(df)
    lstm = LSTMModel(["temperature", "x1"], hidden=8, epochs=3).fit(df, s["train"])
    p = lstm.predict(df, np.array([5, 100]), "temperature")
    assert np.isnan(p[0]) and np.isfinite(p[1])
    assert lstm.predict(df, np.array([100])).shape == (1, len(C.TARGETS))