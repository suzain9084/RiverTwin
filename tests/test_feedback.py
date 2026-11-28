"""Bias corrector behaviour that does not depend on the fitted model."""

import numpy as np
import pytest

from digital_twin.feedback_engine import SeasonalLogBias
from models.model_evaluation import regression_metrics


def test_perfect_forecast_scores():
    scores = regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert scores["nse"] == 1.0
    assert scores["kge"] == 1.0
    assert scores["rmse"] == 0.0


def test_missing_observation_does_not_move_the_bias():
    bias = SeasonalLogBias(half_life_days=14, cap=0.3)
    before = bias.snapshot()
    earlier, later = bias.update(100.0, None, "2014-07-15")
    assert earlier == before
    assert later == before
    assert bias.snapshot() == before


def test_update_uses_the_raw_forecast_residual():
    bias = SeasonalLogBias(half_life_days=0, cap=5)
    bias.update(100.0, 200.0, "2014-07-15")
    expected = float(np.log1p(200.0) - np.log1p(100.0))
    assert bias.bias["monsoon"] == expected
    assert bias.bias["other"] == 0.0


def test_cap_of_zero_leaves_the_forecast_unchanged():
    bias = SeasonalLogBias(half_life_days=14, cap=0.0)
    bias.bias["monsoon"] = 2.0
    assert bias.correct(100.0, "2014-07-15") == pytest.approx(100.0)


def test_non_monsoon_state_is_separate():
    bias = SeasonalLogBias(half_life_days=0, cap=5)
    bias.update(50.0, 80.0, "2014-01-15")
    assert bias.bias["other"] != 0.0
    assert bias.bias["monsoon"] == 0.0
