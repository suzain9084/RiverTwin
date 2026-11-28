"""Ledger order: a forecast is stored before the matching observation."""

import pandas as pd

from acquisition.camels_loader import load_gauge_bundle
from config.settings import get_settings
from digital_twin.feedback_engine import SeasonalLogBias
from digital_twin.historical_replay import daily_table, replay_cycle
from digital_twin.state_updater import persist_events
from digital_twin.synchronization import ChronologyError, assert_issue_is_causal
from preprocessing.feature_engineering import build_supervised
from preprocessing.spatial_alignment import attach_satellite_clock
from storage.database import TwinDB


def test_issue_after_its_target_is_rejected():
    try:
        assert_issue_is_causal("2014-01-15", "2014-01-15", "2014-01-15")
    except ChronologyError:
        return
    raise AssertionError("An issue time equal to the target was accepted")


def test_satellite_age_advances_between_scenes_and_resets_on_a_scene():
    days = pd.date_range("2014-10-01", "2014-10-06", freq="D")
    scenes = pd.DataFrame(
        {
            "scene_id": ["a", "b"],
            "acquired_time": ["2014-10-02T01:00:00Z", "2014-10-05T01:00:00Z"],
            "water_fraction": [0.2, 0.4],
            "inundated_km2": [10.0, 20.0],
        }
    )
    clock = attach_satellite_clock(days, scenes)
    assert pd.isna(clock.loc["2014-10-01", "water_fraction"])
    assert clock.loc["2014-10-02", "satellite_age_days"] == 0
    assert clock.loc["2014-10-04", "water_fraction"] == 0.2
    assert clock.loc["2014-10-04", "satellite_age_days"] == 2
    assert clock.loc["2014-10-05", "water_fraction"] == 0.4
    assert clock.loc["2014-10-05", "satellite_age_days"] == 0


def test_replay_issues_the_forecast_before_it_reads_the_day(tmp_path):
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    frame = build_supervised(bundle, horizon=1, api_decay=settings.api_decay)
    raw = frame["q_lag1"].dropna()
    events = replay_cycle(
        raw_h1=raw,
        discharge=bundle.discharge,
        forcings=bundle.forcings,
        start="2014-01-01",
        end="2014-01-15",
        bias=SeasonalLogBias(14, 0.0),
        phase="replay",
        feature_frame=frame,
        leave_open=False,
    )
    issues = [event for event in events if event["event"] == "issue" and event["horizon"] == 1]
    admits = [event for event in events if event["event"] == "admit"]
    assert issues[0]["target_date"] == pd.Timestamp("2014-01-01")
    assert events.index(issues[0]) < events.index(admits[0])
    for admit in admits:
        issue = next(
            event
            for event in issues
            if event["target_date"] == admit["date"] and event["horizon"] == 1
        )
        close = next(
            event
            for event in events
            if event["event"] == "close" and event["target_date"] == admit["date"] and event["horizon"] == 1
        )
        assert events.index(issue) < events.index(close) < events.index(admit)
        assert issue["raw"] == bundle.discharge.loc[admit["date"] - pd.Timedelta(days=1)]
        assert issue["feature_time"] < admit["date"]

    daily = daily_table(events, bundle.discharge)
    assert len(daily) == 15
    assert daily.iloc[0]["q_raw"] == bundle.discharge.loc["2013-12-31"]

    db = TwinDB(tmp_path / "twin.sqlite")
    db.init_schema()
    persist_events(db, events, "test-model", 14, 0.0)
    db.commit()
    assert db.prediction_before_observation("2014-01-01", 1)
    assert db.prediction_before_observation("2014-01-15", 1)
    duplicate = db.insert_observation(
        {
            "phase": "replay",
            "source": "camels_ind",
            "variable": "discharge",
            "obs_time": "2014-01-01",
            "value": 1.0,
            "unit": "m3/s",
            "spatial_support": "gauge",
            "provenance": "duplicate check",
        }
    )
    assert duplicate is False
    db.close()
