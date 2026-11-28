"""Checks against the local CAMELS-IND files. These fail if the files change shape."""

from acquisition.camels_loader import canonical_gauge_id, discharge_gap_report, load_gauge_bundle
from acquisition.geographical_data import load_catchment_geometry
from config.settings import get_settings
from preprocessing.feature_engineering import FEATURE_COLUMNS, build_supervised
from preprocessing.hydrological_processing import training_high_flow_threshold, validate_bundle


def test_canonical_gauge_id_pads_inconsistent_source_ids():
    assert canonical_gauge_id(7007) == "07007"
    assert canonical_gauge_id("07007") == "07007"
    assert canonical_gauge_id("3001") == "03001"


def test_gomlai_calendar_and_discharge_gap():
    bundle = load_gauge_bundle(get_settings())
    quality = validate_bundle(bundle)
    assert quality["n_days"] == 14976
    assert quality["discharge_missing"] == 700
    assert quality["discharge_missing_outside_known_gap"] == 0
    assert quality["pet_singer_missing_1980"] == 366
    assert all(quality["used_forcing_nulls"][name] == 0 for name in quality["used_forcing_nulls"])
    gap = discharge_gap_report(bundle.discharge)
    assert gap["first"] == "2019-02-01"
    assert gap["last"] == "2020-12-31"
    assert bundle.attributes["cwc_site_name"] == "Gomlai"
    assert bundle.discharge.min() > 0


def test_catchment_polygon_is_gomlai():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    geometry = load_catchment_geometry(settings, bundle.attributes)
    west, south, east, north = geometry["polygon"]["bbox"]
    assert geometry["crs"] == "EPSG:4326"
    assert west < 84.94 < east
    assert south < 21.84 < north
    assert geometry["polygon"]["n_points"] > 100


def test_features_for_a_day_use_only_earlier_observations():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    frame = build_supervised(bundle, horizon=1, api_decay=settings.api_decay)
    target = frame.loc["2014-01-15"]
    assert "y" not in FEATURE_COLUMNS
    assert target["latest_input_date"] == target["issue_date"]
    assert target["issue_date"] < frame.index[frame.index == "2014-01-15"][0]
    assert target["prcp_lag1"] == bundle.forcings.loc["2014-01-14", "prcp"]
    assert target["q_lag1"] == bundle.discharge.loc["2014-01-14"]
    assert target["y"] == bundle.discharge.loc["2014-01-15"]


def test_later_discharge_does_not_change_an_earlier_feature_row():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    before = build_supervised(bundle, horizon=1, api_decay=settings.api_decay).loc["2014-01-15", ["q_lag1", "prcp_lag1", "y"]]
    original = bundle.discharge.copy()
    try:
        bundle.discharge.loc["2014-01-20"] = 99999.0
        after = build_supervised(bundle, horizon=1, api_decay=settings.api_decay).loc["2014-01-15", ["q_lag1", "prcp_lag1", "y"]]
    finally:
        bundle.discharge = original
    assert before["q_lag1"] == after["q_lag1"]
    assert before["prcp_lag1"] == after["prcp_lag1"]
    assert before["y"] == after["y"]


def test_high_flow_threshold_uses_the_training_window_only():
    settings = get_settings()
    bundle = load_gauge_bundle(settings)
    threshold = training_high_flow_threshold(bundle.discharge, "1980-01-01", "2009-12-31", 0.95)
    altered = bundle.discharge.copy()
    altered.loc["2014-01-01":"2018-12-31"] = 50000.0
    again = training_high_flow_threshold(altered, "1980-01-01", "2009-12-31", 0.95)
    assert threshold == again
    assert threshold < 50000
