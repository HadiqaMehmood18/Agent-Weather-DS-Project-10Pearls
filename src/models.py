"""Models. Every model has fit(df, idx) and predict(df, idx): df is the full hourly frame (with y_* targets for
training) and idx are integer row positions, i.e. the forecast origins. Predicting from origin i uses only rows <= i."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    delta=True predicts the CHANGE over 24 h (target minus the current value) and adds it back: a tree model
    cannot predict levels outside the range it was trained on (e.g. a cooler season), but it can predict changes."""

    def __init__(self, kind, target, feats, delta=False, n_estimators=200):
        self.kind, self.target, self.feats, self.delta, self.n_estimators = kind, target, list(feats), delta, n_estimators
        self.name = kind + ("_delta" if delta else "")

    def _pipeline(self):
        if self.kind == "ridge":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=42))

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