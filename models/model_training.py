"""Train the one-day discharge model and choose the bias corrector.

Hyperparameters and the bias half-life are chosen on 2010–2013 only.
The 2014–2018 replay is not used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import Settings
from digital_twin.feedback_engine import SeasonalLogBias
from models.forecasting import LogDischargeModel
from models.model_evaluation import regression_metrics
from preprocessing.feature_engineering import FEATURE_COLUMNS

PARAM_GRID = (
    {
        "name": "leaves31",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 400,
        "min_child_samples": 40,
        "weighted": False,
    },
    {
        "name": "leaves63",
        "num_leaves": 63,
        "learning_rate": 0.05,
        "n_estimators": 400,
        "min_child_samples": 40,
        "weighted": False,
    },
    {
        "name": "weighted",
        "num_leaves": 31,
        "learning_rate": 0.08,
        "n_estimators": 300,
        "min_child_samples": 20,
        "weighted": True,
    },
    {
        "name": "shallow_weighted",
        "num_leaves": 15,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_samples": 60,
        "weighted": True,
    },
)

BIAS_HALF_LIVES = (7, 14, 30, 60)
BIAS_CAPS = (0.0, 0.15, 0.30, 0.50)


def training_rows(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    block = frame.loc[start:end]
    rows = block.dropna(subset=list(FEATURE_COLUMNS) + ["y"])
    if rows.empty:
        raise ValueError(f"No complete training rows in {start}–{end}")
    if rows.index.max() > pd.Timestamp(end):
        raise ValueError("Training rows extend past the training end date")
    return rows


def fit_log_model(frame: pd.DataFrame, params: dict, random_state: int) -> LogDischargeModel:
    import lightgbm as lgb

    target = np.log1p(frame["y"].to_numpy(dtype=float))
    matrix = frame.loc[:, FEATURE_COLUMNS]
    weight = None
    if params.get("weighted"):
        median = float(np.median(frame["y"]))
        if median <= 0:
            raise ValueError("Cannot weight discharges by a non-positive median")
        weight = 1.0 + frame["y"].to_numpy(dtype=float) / median
    regressor = lgb.LGBMRegressor(
        objective="regression",
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
        subsample=0.8,
        colsample_bytree=0.8,
        num_leaves=int(params["num_leaves"]),
        learning_rate=float(params["learning_rate"]),
        n_estimators=int(params["n_estimators"]),
        min_child_samples=int(params["min_child_samples"]),
    )
    regressor.fit(matrix, target, sample_weight=weight)
    return LogDischargeModel(regressor, FEATURE_COLUMNS)


def select_model(frame: pd.DataFrame, settings: Settings) -> tuple[LogDischargeModel, dict, list[dict]]:
    train = training_rows(frame, settings.train_start, settings.train_end)
    valid = training_rows(frame, settings.val_start, settings.val_end)
    trials = []
    winner = None
    winner_model = None
    winner_key = None
    for params in PARAM_GRID:
        model = fit_log_model(train, params, settings.random_state)
        predicted = model.predict_frame(valid)
        scores = regression_metrics(valid.loc[predicted.index, "y"], predicted)
        record = {
            "name": params["name"],
            "num_leaves": params["num_leaves"],
            "learning_rate": params["learning_rate"],
            "n_estimators": params["n_estimators"],
            "min_child_samples": params["min_child_samples"],
            "weighted": params["weighted"],
            **scores,
        }
        trials.append(record)
        key = (scores["kge"] if scores["kge"] is not None else -np.inf, scores["nse"] or -np.inf)
        if winner_key is None or key > winner_key:
            winner_key = key
            winner = record
            winner_model = model
    if winner_model is None or winner is None:
        raise RuntimeError("Model selection did not produce a model")
    return winner_model, winner, trials


def select_bias(raw: pd.Series, observed: pd.Series, settings: Settings) -> tuple[dict, list[dict], dict]:
    """Walk 2010–2013 in order. The test years are not in `raw`."""
    raw_scores = regression_metrics(observed, raw)
    trials = []
    for half_life in BIAS_HALF_LIVES:
        for cap in BIAS_CAPS:
            bias = SeasonalLogBias(half_life, cap, settings.monsoon_months)
            corrected = []
            for day, prediction, obs in zip(raw.index, raw.to_numpy(), observed.to_numpy()):
                corrected.append(bias.correct(float(prediction), day))
                obs_value = None if not np.isfinite(obs) else float(obs)
                bias.update(float(prediction), obs_value, day)
            scores = regression_metrics(observed, corrected)
            trials.append({"half_life_days": half_life, "cap": cap, **scores})
    winner = max(trials, key=lambda trial: (trial["kge"] if trial["kge"] is not None else -np.inf, -trial["cap"]))
    raw_kge = raw_scores["kge"] if raw_scores["kge"] is not None else -np.inf
    if winner["kge"] is None or winner["kge"] < raw_kge + settings.bias_kge_margin:
        chosen = {
            "half_life_days": 14,
            "cap": 0.0,
            "selection": "no_correction",
            "reason": (
                "No bias setting improved validation KGE by the pre-set margin, "
                "so the cap is 0 and the corrected forecast equals the raw forecast."
            ),
            **raw_scores,
        }
    else:
        chosen = {
            **winner,
            "selection": "validation_kge",
            "reason": (
                "Seasonal log-bias half-life and cap maximised validation KGE "
                "by at least the pre-set margin, with a smaller cap preferred on a tie."
            ),
        }
    chosen["validation_raw"] = raw_scores
    return chosen, trials, raw_scores


def annual_refit(frame: pd.DataFrame, replay_daily: pd.DataFrame, params: dict, settings: Settings) -> list[dict]:
    """Refit at each year end and score the next year. This does not replace the frozen replay."""
    rows = []
    dated = replay_daily.copy()
    dated["date"] = pd.to_datetime(dated["date"])
    for year in (2015, 2016, 2017, 2018):
        train_end = f"{year - 1}-12-31"
        train = training_rows(frame, settings.train_start, train_end)
        model = fit_log_model(train, params, settings.random_state)
        target = frame.loc[f"{year}-01-01":f"{year}-12-31"]
        predicted = model.predict_frame(target)
        refit_scores = regression_metrics(target.loc[predicted.index, "y"], predicted)
        frozen = dated.loc[dated["date"].dt.year == year]
        frozen_scores = regression_metrics(frozen["q_obs"], frozen["q_corrected"])
        rows.append(
            {
                "year": year,
                "train_end": train_end,
                "refit_raw": refit_scores,
                "frozen_corrected": frozen_scores,
                "refit_kge_minus_frozen": _delta(refit_scores.get("kge"), frozen_scores.get("kge")),
            }
        )
    return rows


def _delta(left, right):
    if left is None or right is None:
        return None
    return float(left - right)
