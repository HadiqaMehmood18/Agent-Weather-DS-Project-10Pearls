"""Models. Every model has fit(df, idx) and predict(df, idx): df is the full hourly frame (with y_* targets for
training) and idx are integer row positions, i.e. the forecast origins. Predicting from origin i uses only rows <= i."""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

# harmless: scikit-learn's forest prints this once per tree batch with some joblib versions
warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed.*", category=UserWarning)

# physically possible range of every target; predictions are clipped to it
LO_HI = {"us_aqi": (0, 500), "temperature": (-60, 60), "precip_mm": (0, 500), "rain_flag": (0, 1),
         "humidity": (0, 100), "uv_index": (0, 20), "wind_speed": (0, 300),
         "wind_sin": (-1, 1), "wind_cos": (-1, 1)}


def clip(target, y):
    lo, hi = LO_HI[target]
    return np.clip(y, lo, hi)


class NaiveModel:
    """Baseline: the value from 24 hours before the target time, i.e. the current observation."""
    name = "naive_24h"

    def __init__(self, target):
        self.target = target

    def fit(self, df, idx):
        return self

    def predict(self, df, idx):
        return df[self.target].to_numpy(float)[idx]


class SkModel:
    """Classical machine learning: Ridge regression or Random Forest on the engineered features.
    The imputer and scaler live inside the pipeline, so they are fitted on the training rows only.

    delta=True predicts the CHANGE over 24 h (target minus the current value) and adds it back. Two reasons:
    a model of levels drifts towards the average of the training season (a failure that showed up as soon as the
    test period was in a different season), and a model of changes starts from the persistence forecast and only
    has to learn the correction. Because the change is mostly noise, the delta models are strongly regularised:
    Ridge chooses its penalty by time-series cross-validation inside the training period, and the forest needs
    `leaf` samples per leaf, so both shrink towards "no change" when there is little signal."""

    def __init__(self, kind, target, feats, delta=False, n_estimators=200, leaf=3):
        self.kind, self.target, self.feats, self.delta = kind, target, list(feats), delta
        self.n_estimators, self.leaf = n_estimators, leaf
        self.name = kind + ("_delta" if delta else "")

    def _pipeline(self):
        if self.kind == "ridge":
            if self.delta:
                ridge = RidgeCV(alphas=(1, 10, 100, 1000, 10000, 100000), cv=TimeSeriesSplit(n_splits=4))
            else:
                ridge = Ridge(alpha=10.0)
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), ridge)
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=self.leaf, max_features=0.5, n_jobs=-1, random_state=42))

    def fit(self, df, idx):
        d = df.iloc[idx]
        y = d["y_" + self.target].to_numpy(float)
        if self.delta:
            y = y - d[self.target].to_numpy(float)
        self.pipe = self._pipeline().fit(d[self.feats], y)
        return self

    def predict(self, df, idx):
        d = df.iloc[idx]
        p = self.pipe.predict(d[self.feats])
        if self.delta:
            p = p + d[self.target].to_numpy(float)
        return clip(self.target, p)


class SarimaxModel:
    """Statistical family: SARIMAX(1,0,1)x(1,0,0,24), i.e. an ARMA model with a daily seasonal term, per target.
    The parameters are fitted once on the last `fit_window` hours of the training period. To forecast from an
    origin, the Kalman filter is run over the last `window` observations with those fixed parameters (no
    refit) and the value 24 steps ahead is taken. A degenerate series (e.g. no rain at all) falls back to
    persistence."""
    name = "sarimax"
    ORDER, SEASONAL = (1, 0, 1), (1, 0, 0, 24)

    def __init__(self, target, window=192, fit_window=504):
        self.target, self.window, self.fit_window, self.params = target, window, fit_window, None

    def _model(self, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(y, order=self.ORDER, seasonal_order=self.SEASONAL, trend="c",
                       enforce_stationarity=False, enforce_invertibility=False)

    def fit(self, df, idx):
        end = int(np.max(idx))
        y = df[self.target].to_numpy(float)[max(0, end - self.fit_window + 1): end + 1]
        y = y[~np.isnan(y)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = np.asarray(self._model(y).fit(disp=False, maxiter=100).params)
            self.params = params if np.all(np.isfinite(params)) else None
        except Exception:
            self.params = None
        return self

    def predict(self, df, idx):
        series = df[self.target].to_numpy(float)
        out = []
        for i in idx:
            w = series[max(0, i - self.window + 1): i + 1]
            last = w[-1] if len(w) else np.nan
            if self.params is None or len(w) < 60 or np.isnan(w).any():
                out.append(last)                                   # persistence fallback
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out.append(self._model(w).filter(self.params).forecast(C.HORIZON)[-1])
            except Exception:
                out.append(last)
        return clip(self.target, np.asarray(out, float))


def make_windows(X, idx, seq_len):
    """Stack the last `seq_len` rows that end at each origin in idx (shape: origins x seq_len x features).
    Origins with less history than seq_len get no window; `ok` marks the origins that did."""
    idx = np.asarray(idx)
    ok = idx >= seq_len - 1
    if not ok.any():
        return np.empty((0, seq_len, X.shape[1]), np.float32), ok
    return np.stack([X[i - seq_len + 1: i + 1] for i in idx[ok]]).astype(np.float32), ok


class LSTMModel:
    """Deep-learning family: ONE multi-output LSTM for all targets. It reads the last `seq_len` (48) hours of the
    standardised input columns and predicts, for every target, the CHANGE over the next 24 h (standardised);
    the current value is added back. Predicting changes lets the network cope with a new season (like the
    forest with delta=True). Early stopping uses the last 15 % of the training origins."""
    name = "lstm"

    def __init__(self, in_cols, targets=None, seq_len=48, hidden=64, epochs=40, patience=6, seed=42):
        self.in_cols, self.targets = list(in_cols), list(targets or C.TARGETS)
        self.seq_len, self.hidden, self.epochs, self.patience, self.seed = seq_len, hidden, epochs, patience, seed
        self.state, self._net = None, None            # state = network weights as plain numpy arrays

    def __getstate__(self):                            # the torch module itself is never pickled
        d = self.__dict__.copy()
        d["_net"] = None
        return d

    def for_target(self, target):
        return LSTMView(self, target)

    def _scale(self, df):
        X = df[self.in_cols].to_numpy(np.float32)
        return np.nan_to_num((X - self.mu) / self.sd, nan=0.0).astype(np.float32)

    def _change(self, df):
        """Target minus the current value, for all targets (rows without a target give NaN)."""
        return df[["y_" + t for t in self.targets]].to_numpy(np.float32) - df[self.targets].to_numpy(np.float32)

    def _build(self):
        import torch.nn as nn
        n_in, hidden, n_out = len(self.in_cols), self.hidden, len(self.targets)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                self.drop = nn.Dropout(0.1)
                self.head = nn.Linear(hidden, n_out)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(self.drop(out[:, -1]))
        return Net()

    def fit(self, df, idx):
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        idx = np.asarray(idx)
        raw = df[self.in_cols].to_numpy(np.float32)
        self.mu, self.sd = np.nanmean(raw[idx], 0), np.nanstd(raw[idx], 0) + 1e-6
        change = self._change(df)
        self.dmu, self.dsd = np.nanmean(change[idx], 0), np.nanstd(change[idx], 0) + 1e-6
        X, Y = self._scale(df), (change - self.dmu) / self.dsd
        cut = int(len(idx) * 0.85)
        w_tr, ok_tr = make_windows(X, idx[:cut], self.seq_len)
        w_es, ok_es = make_windows(X, idx[cut:], self.seq_len)
        x_tr, y_tr = torch.tensor(w_tr), torch.tensor(Y[idx[:cut]][ok_tr])
        x_es, y_es = torch.tensor(w_es), torch.tensor(Y[idx[cut:]][ok_es])
        net = self._build()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = torch.nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            order = torch.randperm(len(x_tr))
            for b in range(0, len(x_tr), 64):
                j = order[b:b + 64]
                opt.zero_grad()
                loss_fn(net(x_tr[j]), y_tr[j]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(x_es), y_es).item() if len(x_es) else 0.0
            if len(x_es) == 0 or val_loss < best - 1e-4:
                best, bad = val_loss, 0
                best_state = {k: p.detach().cpu().numpy().copy() for k, p in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.state = best_state
        return self

    def predict(self, df, idx, target=None):
        """Predicted values (levels) for all targets, or for one target; NaN for origins with < seq_len hours of history."""
        import torch
        if self._net is None:
            self._net = self._build()
            self._net.load_state_dict({k: torch.tensor(v) for k, v in self.state.items()})
            self._net.eval()
        idx = np.asarray(idx)
        windows, ok = make_windows(self._scale(df), idx, self.seq_len)
        out = np.full((len(idx), len(self.targets)), np.nan, np.float32)
        if ok.any():
            with torch.no_grad():
                out[ok] = self._net(torch.tensor(windows)).numpy()
        levels = out * self.dsd + self.dmu + df[self.targets].to_numpy(np.float32)[idx]
        return levels if target is None else clip(target, levels[:, self.targets.index(target)])


class LSTMView:
    """One target of a shared LSTM, so the LSTM fits the same fit/predict interface as the other models.
    The network is trained once, however many targets ask for it."""
    name = "lstm"

    def __init__(self, lstm, target):
        self.lstm, self.target = lstm, target

    def fit(self, df, idx):
        if self.lstm.state is None:
            self.lstm.fit(df, idx)
        return self

    def predict(self, df, idx):
        return self.lstm.predict(df, idx, self.target)