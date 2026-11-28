"""Causal daily features for a discharge forecast.

A row indexed by target date D, for a horizon of h days, uses observations
from date D-h and earlier. The target value y is Q(D). y is not a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acquisition.camels_loader import GaugeBundle

FEATURE_COLUMNS = (
    "prcp_lag1",
    "prcp_lag2",
    "prcp_lag3",
    "prcp_lag5",
    "prcp_lag7",
    "prcp_sum3",
    "prcp_sum7",
    "prcp_sum15",
    "prcp_sum30",
    "api_lag1",
    "pet_lag1",
    "aet_lag1",
    "sm1_lag1",
    "sm2_lag1",
    "sm3_lag1",
    "sm4_lag1",
    "tmax_lag1",
    "tmin_lag1",
    "q_lag1",
    "q_lag2",
    "q_lag3",
    "doy_sin",
    "doy_cos",
)


def antecedent_precip_index(precip: np.ndarray, decay: float) -> np.ndarray:
    """API(t) = decay * API(t-1) + P(t). Day t does not use later rainfall."""
    api = np.zeros(len(precip), dtype=float)
    if len(precip) == 0:
        return api
    api[0] = float(precip[0])
    for i in range(1, len(precip)):
        api[i] = decay * api[i - 1] + float(precip[i])
    return api


def build_supervised(bundle: GaugeBundle, horizon: int, api_decay: float) -> pd.DataFrame:
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    frame = bundle.forcings.copy()
    frame["q"] = bundle.discharge.reindex(frame.index)
    prcp = frame["prcp"]
    api = pd.Series(antecedent_precip_index(prcp.to_numpy(dtype=float), api_decay), index=frame.index)

    out = pd.DataFrame(index=frame.index)
    out.index.name = "target_date"
    for lag in (1, 2, 3, 5, 7):
        out[f"prcp_lag{lag}"] = prcp.shift(horizon + lag - 1)
    for window in (3, 7, 15, 30):
        out[f"prcp_sum{window}"] = prcp.rolling(window, min_periods=window).sum().shift(horizon)
    out["api_lag1"] = api.shift(horizon)
    out["pet_lag1"] = frame["pet_gleam"].shift(horizon)
    out["aet_lag1"] = frame["aet_gleam"].shift(horizon)
    out["sm1_lag1"] = frame["sm_lvl1"].shift(horizon)
    out["sm2_lag1"] = frame["sm_lvl2"].shift(horizon)
    out["sm3_lag1"] = frame["sm_lvl3"].shift(horizon)
    out["sm4_lag1"] = frame["sm_lvl4"].shift(horizon)
    out["tmax_lag1"] = frame["tmax"].shift(horizon)
    out["tmin_lag1"] = frame["tmin"].shift(horizon)
    out["q_lag1"] = frame["q"].shift(horizon)
    out["q_lag2"] = frame["q"].shift(horizon + 1)
    out["q_lag3"] = frame["q"].shift(horizon + 2)
    doy = out.index.dayofyear.to_numpy()
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["y"] = frame["q"]
    out["issue_date"] = out.index - pd.to_timedelta(horizon, unit="D")
    out["latest_input_date"] = out["issue_date"]
    out["horizon_days"] = horizon
    return out


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Supervised frame is missing features: {missing}")
    return frame.loc[:, FEATURE_COLUMNS]
