"""LightGBM discharge model trained on log1p(Q) and reported in m3/s."""

from __future__ import annotations

import numpy as np
import pandas as pd


class LogDischargeModel:
    def __init__(self, regressor, feature_columns: tuple[str, ...]):
        self.regressor = regressor
        self.feature_columns = tuple(feature_columns)

    def predict_frame(self, frame: pd.DataFrame) -> pd.Series:
        block = frame.dropna(subset=list(self.feature_columns))
        matrix = block.loc[:, self.feature_columns]
        log_pred = self.regressor.predict(matrix)
        values = np.maximum(np.expm1(np.asarray(log_pred, dtype=float)), 0.0)
        return pd.Series(values, index=block.index, name="raw")
