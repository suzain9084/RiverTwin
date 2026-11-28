"""Seasonal bias correction for the raw discharge forecast.

The corrector is not a retraining step. It keeps two exponential moving
averages of the raw model's error in log1p(discharge): one for June–September
and one for the rest of the year. The correction applied to a forecast is the
bias known before that day's observation is read.

The residual is always raw forecast versus observation. Updating from the
corrected forecast would chase the corrector itself.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


class SeasonalLogBias:
    def __init__(self, half_life_days: float, cap: float, monsoon_months: tuple[int, ...] = (6, 7, 8, 9)):
        self.half_life_days = float(half_life_days)
        self.cap = float(cap)
        self.monsoon_months = set(monsoon_months)
        self.bias = {"monsoon": 0.0, "other": 0.0}
        if self.half_life_days <= 0:
            self.alpha = 1.0
        else:
            self.alpha = 1.0 - math.exp(-math.log(2.0) / self.half_life_days)

    def season(self, day) -> str:
        month = pd.Timestamp(day).month
        return "monsoon" if month in self.monsoon_months else "other"

    def snapshot(self) -> dict[str, float]:
        return {"monsoon": float(self.bias["monsoon"]), "other": float(self.bias["other"])}

    def correct(self, raw: float, day) -> float:
        shift = float(np.clip(self.bias[self.season(day)], -self.cap, self.cap))
        return float(max(np.expm1(np.log1p(max(raw, 0.0)) + shift), 0.0))

    def update(self, raw: float, observed: float | None, day) -> tuple[dict[str, float], dict[str, float]]:
        """Return bias before and after this observation. Missing data leaves the bias unchanged."""
        before = self.snapshot()
        if observed is None or not np.isfinite(observed):
            return before, self.snapshot()
        residual = float(np.log1p(max(observed, 0.0)) - np.log1p(max(raw, 0.0)))
        key = self.season(day)
        self.bias[key] = (1.0 - self.alpha) * self.bias[key] + self.alpha * residual
        return before, self.snapshot()
