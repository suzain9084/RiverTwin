"""Run the Gomlai flood digital twin: train, replay, score, and write outputs.

The satellite branch is used only when a scene cache exists or when this
script is started with --gee and Earth Engine is authenticated.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from acquisition.camels_loader import load_gauge_bundle, write_data_dictionary
from acquisition.gee_sentinel import SatelliteUnavailable, acquire_scenes, load_scene_cache
from acquisition.geographical_data import load_catchment_geometry, write_geojson
from config.settings import get_settings
from digital_twin.feedback_engine import SeasonalLogBias
from digital_twin.historical_replay import daily_table, replay_cycle
from digital_twin.physical_system import physical_system_record
from digital_twin.state_updater import persist_events, persist_history
from digital_twin.synchronization import iso_date
from models.model_evaluation import high_flow_mask, regression_metrics, spike_mask
from models.model_registry import save_model
from models.model_training import annual_refit, fit_log_model, select_bias, select_model, training_rows
from preprocessing.feature_engineering import FEATURE_COLUMNS, build_supervised
from preprocessing.hydrological_processing import training_high_flow_threshold, validate_bundle
from preprocessing.satellite_processing import validate_scene_table
from storage.database import TwinDB, attributes_json
from storage.logutil import setup_logging
from visualization.plots import write_figures


def run(settings, use_gee: bool = False) -> dict:
    settings.outputs.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(settings.outputs / "twin.log")
    logger.info("Loading CAMELS-IND gauge %s", settings.gauge_id)
    bundle = load_gauge_bundle(settings)
    quality = validate_bundle(bundle)
    if quality["discharge_missing_outside_known_gap"] != 0:
        raise RuntimeError(f"Unexpected discharge gaps: {quality}")
    if quality["pet_singer_missing_1980"] != 366:
        raise RuntimeError(f"Expected the Singer PET column to be empty for 1980: {quality}")
    write_data_dictionary(bundle, settings.outputs / "data_dictionary.json")

    geometry = load_catchment_geometry(settings, bundle.attributes)
    write_geojson(geometry, settings.outputs / "catchment_07007.geojson")
    system = physical_system_record(bundle, geometry)
    (settings.outputs / "physical_system.json").write_text(json.dumps(system, indent=2), encoding="utf-8")

    logger.info("Building causal features")
    frame = build_supervised(bundle, settings.horizon_primary, settings.api_decay)
    frame_h3 = build_supervised(bundle, settings.horizon_secondary, settings.api_decay)
    logger.info("Selecting the one-day model on 2010–2013")
    model, chosen_model, model_trials = select_model(frame, settings)
    params = {
        "name": chosen_model["name"],
        "num_leaves": chosen_model["num_leaves"],
        "learning_rate": chosen_model["learning_rate"],
        "n_estimators": chosen_model["n_estimators"],
        "min_child_samples": chosen_model["min_child_samples"],
        "weighted": chosen_model["weighted"],
    }
    model_path = settings.model_dir / f"{settings.model_version}.txt"
    save_model(model, model_path, {"model_version": settings.model_version, "params": params, "features": list(FEATURE_COLUMNS)})
    h3_train = training_rows(frame_h3, settings.train_start, settings.train_end)
    model_h3 = fit_log_model(h3_train, params, settings.random_state)
    save_model(
        model_h3,
        settings.model_dir / f"{settings.model_version}-h3.txt",
        {"model_version": settings.model_version + "-h3", "params": params, "note": "hyperparameters inherited from the one-day model"},
    )

    raw = model.predict_frame(frame)
    raw_h3 = model_h3.predict_frame(frame_h3)
    val_raw = raw.loc[settings.val_start:settings.val_end]
    val_obs = bundle.discharge.loc[val_raw.index]
    logger.info("Selecting bias correction on the validation walk")
    bias_choice, bias_trials, _raw_val = select_bias(val_raw, val_obs, settings)

    scenes, satellite_status = _satellite(settings, geometry, use_gee, logger)
    satellite_report = validate_scene_table(scenes)

    bias = SeasonalLogBias(bias_choice["half_life_days"], bias_choice["cap"], settings.monsoon_months)
    logger.info("Validation cycle 2010–2013")
    validation_events = replay_cycle(
        raw_h1=raw,
        discharge=bundle.discharge,
        forcings=bundle.forcings,
        start=settings.val_start,
        end=settings.val_end,
        bias=bias,
        phase="validation",
        feature_frame=frame,
        raw_h3=None,
        feature_frame_h3=None,
        scenes=scenes,
        leave_open=False,
    )
    logger.info("Replay cycle 2014–2018")
    replay_events = replay_cycle(
        raw_h1=raw,
        discharge=bundle.discharge,
        forcings=bundle.forcings,
        start=settings.replay_start,
        end=settings.replay_end,
        bias=bias,
        phase="replay",
        feature_frame=frame,
        raw_h3=raw_h3,
        feature_frame_h3=frame_h3,
        scenes=scenes,
        leave_open=True,
    )
    replay_daily = daily_table(replay_events, bundle.discharge)
    validation_daily = daily_table(validation_events, bundle.discharge)

    threshold = training_high_flow_threshold(
        bundle.discharge, settings.train_start, settings.train_end, settings.high_flow_quantile
    )
    evaluation = _evaluate(
        settings,
        quality,
        system,
        chosen_model,
        model_trials,
        bias_choice,
        bias_trials,
        replay_daily,
        validation_daily,
        threshold,
        frame,
        params,
        satellite_status,
        satellite_report,
        replay_events,
    )
    evaluation["annual_refit"] = annual_refit(frame, replay_daily, params, settings)
    evaluation["published_lstm"] = _published_lstm(settings, replay_daily)

    if settings.db_path.exists():
        settings.db_path.unlink()
    db = TwinDB(settings.db_path)
    try:
        db.init_schema()
        db.insert_catchment(
            {
                "gauge_id": system["gauge_id"],
                "name": system["name"],
                "river": system["river"],
                "basin": system["basin"],
                "lat": system["lat"],
                "lon": system["lon"],
                "area_km2": system["area_km2"],
                "attributes_json": attributes_json(bundle.attributes),
            }
        )
        db.insert_model_version(
            {
                "version_id": settings.model_version,
                "algorithm": "lightgbm_log1p_discharge",
                "train_start": settings.train_start,
                "train_end": settings.train_end,
                "params_json": json.dumps(params),
                "features_json": json.dumps(list(FEATURE_COLUMNS)),
                "val_nse": chosen_model["nse"],
                "val_kge": chosen_model["kge"],
                "val_rmse": chosen_model["rmse"],
                "artifact_path": str(model_path),
            }
        )
        logger.info("Writing history and both cycles to SQLite")
        persist_history(db, bundle.daily, settings.series_start, settings.train_end)
        persist_events(db, validation_events, settings.model_version, bias_choice["half_life_days"], bias_choice["cap"])
        persist_events(db, replay_events, settings.model_version, bias_choice["half_life_days"], bias_choice["cap"])
        for sample in ("2014-01-01", "2017-07-27", "2018-12-31"):
            if not db.prediction_before_observation(sample, 1):
                raise RuntimeError(f"Prediction for {sample} was not stored before its observation")
        _write_status(db, settings, evaluation, satellite_status, threshold)
        db.commit()
    finally:
        db.close()

    replay_daily.to_csv(settings.outputs / "replay_daily.csv", index=False)
    validation_daily.to_csv(settings.outputs / "validation_daily.csv", index=False)
    (settings.outputs / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    write_figures(replay_daily, settings.figure_dir)
    results_path = settings.project_root / "docs" / "experimental_results.md"
    results_path.write_text(_results_markdown(evaluation), encoding="utf-8")
    logger.info("Replay NSE raw %.3f corrected %.3f", evaluation["test"]["raw"]["nse"], evaluation["test"]["corrected"]["nse"])
    logger.info("Wrote %s", results_path)
    return evaluation


def _satellite(settings, geometry, use_gee: bool, logger):
    cached = load_scene_cache(settings.scene_cache)
    if not cached.empty:
        logger.info("Using cached Sentinel-1 scene table with %s scenes", len(cached))
        return cached, "cached_scenes"
    if not use_gee:
        logger.info("No Sentinel-1 cache and --gee was not set. Satellite state stays empty.")
        return cached, "not_requested"
    try:
        logger.info("Requesting Sentinel-1 scenes from Earth Engine")
        scenes = acquire_scenes(geometry, "2014-10-01", "2019-01-01", settings.scene_cache)
    except SatelliteUnavailable as exc:
        logger.warning("%s", exc)
        return cached, f"unavailable: {exc}"
    return scenes, "acquired"


def _evaluate(
    settings,
    quality,
    system,
    chosen_model,
    model_trials,
    bias_choice,
    bias_trials,
    replay_daily,
    validation_daily,
    threshold,
    frame,
    params,
    satellite_status,
    satellite_report,
    replay_events,
) -> dict:
    scored = replay_daily.copy()
    scored["date"] = pd.to_datetime(scored["date"])
    scored = scored.set_index("date")
    high = high_flow_mask(scored["q_obs"], threshold)
    spikes = spike_mask(scored["q_obs"], threshold)
    rise = (scored["q_obs"] > 1.5 * scored["q_obs"].shift(1)) & (scored["q_obs"] >= threshold)
    peaks = []
    for year, block in scored.groupby(scored.index.year):
        if block["q_obs"].notna().sum() == 0:
            continue
        day = block["q_obs"].idxmax()
        row = block.loc[day]
        peaks.append(
            {
                "year": int(year),
                "date": iso_date(day),
                "observed_m3s": float(row["q_obs"]),
                "raw_m3s": None if pd.isna(row["q_raw"]) else float(row["q_raw"]),
                "corrected_m3s": None if pd.isna(row["q_corrected"]) else float(row["q_corrected"]),
                "persistence_m3s": None if pd.isna(row["q_persistence"]) else float(row["q_persistence"]),
                "flagged_one_day_spike": bool(spikes.loc[day]),
            }
        )
    open_forecasts = [
        {
            "target_date": iso_date(event["target_date"]),
            "horizon_days": int(event["horizon"]),
            "issue_date": iso_date(event["issue_date"]),
            "raw_m3s": event["raw"],
            "corrected_m3s": event["corrected"],
        }
        for event in replay_events
        if event["event"] == "issue" and not _closed(event, replay_events)
    ]
    return {
        "gauge_id": settings.gauge_id,
        "site": system["name"],
        "river": system["river"],
        "area_km2": system["area_km2"],
        "data_quality": quality,
        "model_version": settings.model_version,
        "model_params": params,
        "features": list(FEATURE_COLUMNS),
        "high_flow_threshold_m3s": threshold,
        "high_flow_rule": f"training-period quantile {settings.high_flow_quantile} of observed discharge",
        "validation_model_trials": model_trials,
        "selected_model_validation": {key: chosen_model[key] for key in ("name", "n", "rmse", "mae", "nse", "kge", "r2")},
        "bias": {
            "half_life_days": bias_choice["half_life_days"],
            "cap": bias_choice["cap"],
            "selection": bias_choice["selection"],
            "reason": bias_choice["reason"],
            "trials": bias_trials,
        },
        "validation_cycle": {
            "raw": regression_metrics(validation_daily["q_obs"], validation_daily["q_raw"]),
            "corrected": regression_metrics(validation_daily["q_obs"], validation_daily["q_corrected"]),
        },
        "test": {
            "persistence": regression_metrics(scored["q_obs"], scored["q_persistence"]),
            "raw": regression_metrics(scored["q_obs"], scored["q_raw"]),
            "corrected": regression_metrics(scored["q_obs"], scored["q_corrected"]),
            "high_flow_persistence": regression_metrics(scored.loc[high, "q_obs"], scored.loc[high, "q_persistence"]),
            "high_flow_raw": regression_metrics(scored.loc[high, "q_obs"], scored.loc[high, "q_raw"]),
            "high_flow_corrected": regression_metrics(scored.loc[high, "q_obs"], scored.loc[high, "q_corrected"]),
            "without_flagged_spikes_raw": regression_metrics(scored.loc[~spikes, "q_obs"], scored.loc[~spikes, "q_raw"]),
            "without_flagged_spikes_corrected": regression_metrics(
                scored.loc[~spikes, "q_obs"], scored.loc[~spikes, "q_corrected"]
            ),
            "rising_limb_persistence": regression_metrics(scored.loc[rise, "q_obs"], scored.loc[rise, "q_persistence"]),
            "rising_limb_raw": regression_metrics(scored.loc[rise, "q_obs"], scored.loc[rise, "q_raw"]),
            "rising_limb_corrected": regression_metrics(scored.loc[rise, "q_obs"], scored.loc[rise, "q_corrected"]),
            "horizon_3_raw": regression_metrics(scored["q_obs"], scored["q_h3_raw"]),
            "peaks": peaks,
            "n_flagged_spikes": int(spikes.fillna(False).sum()),
        },
        "open_forecast_at_replay_end": open_forecasts,
        "satellite": {
            "status": satellite_status,
            "scene_table_status": satellite_report.get("status"),
            "n_scenes": satellite_report.get("n_scenes", 0),
        },
        "chronology": {
            "train": [settings.train_start, settings.train_end],
            "validation": [settings.val_start, settings.val_end],
            "replay": [settings.replay_start, settings.replay_end],
            "feature_columns_exclude_target": "y" not in FEATURE_COLUMNS,
        },
    }


def _published_lstm(settings, replay_daily) -> dict:
    path = settings.camels_root / "streamflow_timeseries" / "lstm_pred_streamflow.csv"
    if not path.exists():
        return {
            "status": "file_absent",
            "note": "The published CAMELS-IND LSTM file is not in this workspace.",
        }
    frame = pd.read_csv(path, usecols=["year", "month", "day", settings.streamflow_column])
    frame["date"] = pd.to_datetime({"year": frame["year"], "month": frame["month"], "day": frame["day"]})
    series = frame.set_index("date")[settings.streamflow_column]
    daily = replay_daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    merged = daily.merge(series.rename("q_lstm"), left_on="date", right_index=True, how="left")
    return {
        "status": "scored_as_reference_hindcast",
        "note": (
            "This is the published CAMELS-IND regional LSTM series. It is not an input "
            "to this twin and it is not a held-out competitor: the original regional model "
            "may have been trained on this gauge."
        ),
        "metrics": regression_metrics(merged["q_obs"], merged["q_lstm"]),
    }


def _write_status(db, settings, evaluation, satellite_status, threshold) -> None:
    pairs = {
        "gauge_id": settings.gauge_id,
        "model_version": settings.model_version,
        "replay_start": settings.replay_start,
        "replay_end": settings.replay_end,
        "last_admitted_date": settings.replay_end,
        "satellite_status": satellite_status,
        "bias_half_life_days": str(evaluation["bias"]["half_life_days"]),
        "bias_cap": str(evaluation["bias"]["cap"]),
        "bias_selection": evaluation["bias"]["selection"],
        "high_flow_threshold_m3s": f"{threshold:.4f}",
        "n_predictions": str(db.count("predictions")),
        "n_residuals": str(db.count("residuals")),
        "n_observations": str(db.count("observations")),
        "n_scenes": str(db.count("satellite_scenes")),
        "synchronization": "historical_replay",
    }
    for key, value in pairs.items():
        db.set_status(key, value)


def _closed(event, events) -> bool:
    target = iso_date(event["target_date"])
    return any(
        item["event"] == "close" and iso_date(item["target_date"]) == target and item["horizon"] == event["horizon"]
        for item in events
    )


def _results_markdown(evaluation: dict) -> str:
    test = evaluation["test"]
    lines = [
        "# Experimental results",
        "",
        "These numbers were written by `python main.py` from `outputs/evaluation.json`.",
        "They are the Gomlai replay, gauge 07007. They are not literature values.",
        "",
        "## Design",
        "",
        f"- Gauge: {evaluation['site']} (`{evaluation['gauge_id']}`), {evaluation['river']}, area {evaluation['area_km2']:.0f} km².",
        f"- Model: {evaluation['model_version']}, parameters `{evaluation['model_params']}`.",
        f"- Train 1980–2009, validation 2010–2013, replay 2014–2018.",
        f"- High-flow threshold, frozen from the training discharge: {evaluation['high_flow_threshold_m3s']:.1f} m³/s.",
        f"- Bias corrector: half-life {evaluation['bias']['half_life_days']} days, cap {evaluation['bias']['cap']}.",
        f"- Bias decision: {evaluation['bias']['selection']}. {evaluation['bias']['reason']}",
        f"- Satellite: {evaluation['satellite']['status']}; scene table {evaluation['satellite']['scene_table_status']}.",
        "",
        "## One-day discharge on 2014–2018",
        "",
        _metric_table(
            [
                ("Persistence", test["persistence"]),
                ("Raw model", test["raw"]),
                ("Corrected model", test["corrected"]),
            ]
        ),
        "",
        "## High-flow days and rising limbs",
        "",
        "High-flow days are observed discharge at or above the training threshold.",
        "A rising limb is a high-flow day at least 1.5 times the previous day's discharge.",
        "",
        _metric_table(
            [
                ("High-flow persistence", test["high_flow_persistence"]),
                ("High-flow raw", test["high_flow_raw"]),
                ("High-flow corrected", test["high_flow_corrected"]),
                ("Rising-limb persistence", test["rising_limb_persistence"]),
                ("Rising-limb raw", test["rising_limb_raw"]),
                ("Rising-limb corrected", test["rising_limb_corrected"]),
            ]
        ),
        "",
        f"Flagged one-day spikes in the replay, excluded only from the sensitivity row: {test['n_flagged_spikes']}.",
        "",
        _metric_table(
            [
                ("Raw without flagged spikes", test["without_flagged_spikes_raw"]),
                ("Corrected without flagged spikes", test["without_flagged_spikes_corrected"]),
            ]
        ),
        "",
        "## Annual peaks",
        "",
        "| Year | Date | Observed | Raw | Corrected | Persistence | Spike flag |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for peak in test["peaks"]:
        lines.append(
            "| {year} | {date} | {observed_m3s:.1f} | {raw} | {corrected} | {persistence} | {flag} |".format(
                year=peak["year"],
                date=peak["date"],
                observed_m3s=peak["observed_m3s"],
                raw=_num(peak["raw_m3s"]),
                corrected=_num(peak["corrected_m3s"]),
                persistence=_num(peak["persistence_m3s"]),
                flag="yes" if peak["flagged_one_day_spike"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "## Three-day raw forecast",
            "",
            "The three-day model inherits the one-day hyperparameters. It does not update the bias corrector.",
            "",
            _metric_table([("Horizon 3 raw", test["horizon_3_raw"])]),
            "",
            "## Scheduled refit",
            "",
            "Each row trains on every complete day from 1980 through the previous year and scores that year.",
            "The operating replay is still the frozen 1980–2009 model. A positive difference means the refit had a higher KGE.",
            "",
            "| Year | Train through | Refit KGE | Frozen corrected KGE | Refit − frozen |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in evaluation["annual_refit"]:
        lines.append(
            f"| {row['year']} | {row['train_end']} | {_num(row['refit_raw']['kge'])} | "
            f"{_num(row['frozen_corrected']['kge'])} | {_num(row['refit_kge_minus_frozen'])} |"
        )
    lstm = evaluation["published_lstm"]
    lines.extend(["", "## Published CAMELS-IND LSTM", "", lstm["note"] if "note" in lstm else lstm.get("status", "")])
    if "metrics" in lstm:
        lines.extend(["", _metric_table([("Published LSTM series", lstm["metrics"])])])
    lines.extend(
        [
            "",
            "## What these scores do not show",
            "",
            "- They do not show live synchronization with the Brahmani.",
            "- They do not show pixel flood extent. Sentinel-1 catchment water fraction is a separate state and is empty unless a scene table has been acquired.",
            "- " + _kge_note(test),
            "- The one-day spike rule compares a day with both neighbours. 27 July 2017 is not flagged, because 28 July is also extreme. Both days remain in the main scores.",
            "- Annual peaks are still under-predicted. A high NSE on all days does not mean the flood peak is reproduced.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _metric_table(rows: list[tuple[str, dict]]) -> str:
    header = "| Series | n | RMSE | MAE | NSE | KGE | R² |"
    rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    body = []
    for name, scores in rows:
        body.append(
            f"| {name} | {scores['n']} | {_num(scores['rmse'])} | {_num(scores['mae'])} | "
            f"{_num(scores['nse'])} | {_num(scores['kge'])} | {_num(scores['r2'])} |"
        )
    return "\n".join([header, rule, *body])


def _kge_note(test: dict) -> str:
    persistence = test["persistence"]
    raw = test["raw"]
    if (
        persistence.get("kge") is not None
        and raw.get("kge") is not None
        and persistence["kge"] > raw["kge"]
        and raw.get("nse") is not None
        and persistence.get("nse") is not None
        and raw["nse"] > persistence["nse"]
    ):
        return (
            "On all days, persistence has the higher KGE because a one-day lag already matches "
            "the mean and the variance. The raw model has the lower RMSE and the higher NSE. "
            "The useful comparison for floods is the high-flow and rising-limb block, where persistence collapses."
        )
    return "Compare NSE and RMSE as well as KGE. A one-day persistence forecast is a strong all-day baseline."


def _num(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Gomlai flood digital twin replay.")
    parser.add_argument(
        "--gee",
        action="store_true",
        help="Acquire Sentinel-1 catchment statistics from Google Earth Engine.",
    )
    args = parser.parse_args()
    run(get_settings(), use_gee=args.gee)


if __name__ == "__main__":
    main()
