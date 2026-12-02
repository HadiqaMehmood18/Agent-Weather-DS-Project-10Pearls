"""Models. Every model has fit(df, idx) and predict(df, idx): df is the full hourly frame (with y_* targets for
training) and idx are integer row positions, i.e. the forecast origins. Predicting from origin i uses only rows <= i."""


class NaiveModel:
    """Baseline: the value from 24 hours before the target time, i.e. the current observation."""
    name = "naive_24h"

    def __init__(self, target):
        self.target = target

    def fit(self, df, idx):
        return self

    def predict(self, df, idx):
        return df[self.target].to_numpy(float)[idx]