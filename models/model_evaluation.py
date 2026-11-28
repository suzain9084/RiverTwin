"""Scores for discharge forecasts. Inputs are paired observation and prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(observed, predicted) -> dict:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(observed) & np.isfinite(predicted)
    observed = observed[mask]
    predicted = predicted[mask]
    count = int(len(observed))
    if count == 0:
        return {"n": 0, "rmse": None, "mae": None, "nse": None, "kge": None, "r2": None}
    error = predicted - observed
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    centered = observed - np.mean(observed)
    denom = float(np.sum(centered**2))
    nse = float(1.0 - np.sum(error**2) / denom) if denom > 0 else None
    if np.std(observed) == 0 or np.std(predicted) == 0:
        correlation = None
        kge = None
        r2 = None
    else:
        correlation = float(np.corrcoef(observed, predicted)[0, 1])
        alpha = float(np.std(predicted) / np.std(observed))
        beta = float(np.mean(predicted) / np.mean(observed)) if np.mean(observed) != 0 else None
        if beta is None or not np.isfinite(correlation):
            kge = None
        else:
            kge = float(1.0 - np.sqrt((correlation - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
        r2 = None if correlation is None else float(correlation**2)
    return {"n": count, "rmse": rmse, "mae": mae, "nse": nse, "kge": kge, "r2": r2}


def high_flow_mask(observed, threshold: float) -> np.ndarray:
    values = np.asarray(observed, dtype=float)
    return np.isfinite(values) & (values >= threshold)


def spike_mask(observed: pd.Series, threshold: float) -> pd.Series:
    """One-day spikes, for a sensitivity table. This is not a model feature."""
    previous = observed.shift(1)
    following = observed.shift(-1)
    return (observed > 2.5 * np.maximum(previous, following)) & (observed >= threshold)


def subset_metrics(frame: pd.DataFrame, mask, prediction_column: str) -> dict:
    block = frame.loc[mask]
    return regression_metrics(block["q_obs"], block[prediction_column])
