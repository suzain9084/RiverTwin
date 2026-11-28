"""A small real-data model fit. The full 1980–2009 search runs in main.py."""

from acquisition.camels_loader import load_gauge_bundle
from config.settings import get_settings
from models.model_training import fit_log_model, training_rows
from preprocessing.feature_engineering import FEATURE_COLUMNS, build_supervised


def test_short_lightgbm_fit_predicts_positive_discharge():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    frame = build_supervised(bundle, horizon=1, api_decay=settings.api_decay)
    train = training_rows(frame, "2008-01-01", "2009-06-30")
    model = fit_log_model(
        train,
        {
            "num_leaves": 8,
            "learning_rate": 0.1,
            "n_estimators": 20,
            "min_child_samples": 20,
            "weighted": False,
        },
        settings.random_state,
    )
    predicted = model.predict_frame(frame.loc["2009-07-01":"2009-07-10"])
    assert len(predicted) == 10
    assert (predicted > 0).all()
    assert "y" not in model.feature_columns
    assert model.feature_columns == FEATURE_COLUMNS


def test_training_rows_stop_at_the_requested_end():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    frame = build_supervised(bundle, horizon=1, api_decay=settings.api_decay)
    rows = training_rows(frame, "1980-01-01", "2009-12-31")
    assert rows.index.max() <= __import__("pandas").Timestamp("2009-12-31")
    assert rows.index.min() >= __import__("pandas").Timestamp("1980-01-01")
