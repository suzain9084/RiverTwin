"""Write replay events into the ledger in event order.

Prediction rows are inserted when the forecast is issued. Observation rows
for the same target day are inserted later, when that day is admitted.
"""

from __future__ import annotations

from acquisition.camels_loader import UNITS
from digital_twin.synchronization import iso_date
from storage.database import TwinDB

OBSERVATION_FIELDS = (
    ("discharge", "discharge", "m3/s", "gauge", "CAMELS-IND streamflow_observed.csv"),
    ("prcp", "prcp", "mm/day", "catchment", "CAMELS-IND catchment_mean_forcings"),
    ("pet_gleam", "pet_gleam", "mm/day", "catchment", "CAMELS-IND catchment_mean_forcings"),
    ("aet_gleam", "aet_gleam", "mm/day", "catchment", "CAMELS-IND catchment_mean_forcings"),
    ("sm_lvl1", "sm_lvl1", "kg/m2", "catchment", "CAMELS-IND catchment_mean_forcings"),
)


def persist_events(db: TwinDB, events: list[dict], model_version: str, half_life: float, cap: float) -> None:
    prediction_ids: dict[tuple[str, int], int] = {}
    for event in events:
        if event["event"] == "issue":
            _persist_issue(db, event, model_version, half_life, cap, prediction_ids)
        elif event["event"] == "close":
            _persist_close(db, event, prediction_ids)
        elif event["event"] == "admit":
            _persist_admit(db, event, model_version)
        else:
            raise ValueError(f"Unknown event {event['event']}")


def persist_history(db: TwinDB, daily, start: str, end: str) -> int:
    """Bulk-load days that predate the day-by-day cycle."""
    block = daily.loc[start:end]
    rows = []
    states = []
    for day, row in block.iterrows():
        obs_time = iso_date(day)
        for field, variable, unit, support, provenance in OBSERVATION_FIELDS:
            value = row[field] if field in row.index else row.get(field)
            if value is None or _missing(value):
                continue
            rows.append(
                {
                    "phase": "history",
                    "source": "camels_ind",
                    "variable": variable,
                    "obs_time": obs_time,
                    "value": float(value),
                    "unit": unit,
                    "spatial_support": support,
                    "provenance": provenance,
                }
            )
        if not _missing(row["discharge"]):
            states.append(
                {
                    "phase": "history",
                    "state_time": obs_time,
                    "kind": "observed",
                    "variable": "discharge",
                    "value": float(row["discharge"]),
                    "unit": "m3/s",
                    "source": "camels_ind",
                    "model_version": None,
                    "note": "ingested before the day-by-day cycle",
                }
            )
    written = db.bulk_observations(rows)
    for state in states:
        db.insert_state(state)
    db.insert_log("history", end, "bulk_ingest", f"observations={written}; states={len(states)}")
    return written


def _persist_issue(db, event, model_version, half_life, cap, prediction_ids) -> None:
    target = iso_date(event["target_date"])
    variable = "discharge" if event["horizon"] == 1 else "discharge_h3"
    prediction_id = db.insert_prediction(
        {
            "phase": event["phase"],
            "issued_time": iso_date(event["issue_date"]),
            "target_time": target,
            "horizon_days": int(event["horizon"]),
            "target_variable": variable,
            "raw_value": event["raw"],
            "model_version": model_version,
            "feature_time": iso_date(event["feature_time"]),
        }
    )
    prediction_ids[(target, int(event["horizon"]))] = prediction_id
    db.insert_state(
        {
            "phase": event["phase"],
            "state_time": target,
            "kind": "predicted",
            "variable": variable,
            "value": event["raw"],
            "unit": "m3/s",
            "source": "forecast",
            "model_version": model_version,
            "note": f"issued {iso_date(event['issue_date'])}; feature_time {iso_date(event['feature_time'])}",
        }
    )
    if event["horizon"] == 1 and event["corrected"] is not None:
        db.insert_correction(
            {
                "prediction_id": prediction_id,
                "season": "monsoon" if _month(target) in (6, 7, 8, 9) else "other",
                "bias_monsoon_before": event["bias_monsoon"],
                "bias_other_before": event["bias_other"],
                "bias_monsoon_after": event["bias_monsoon"],
                "bias_other_after": event["bias_other"],
                "corrected_value": event["corrected"],
                "half_life_days": half_life,
                "cap": cap,
                "observation_present": 0,
            }
        )
        db.insert_state(
            {
                "phase": event["phase"],
                "state_time": target,
                "kind": "corrected",
                "variable": "discharge",
                "value": event["corrected"],
                "unit": "m3/s",
                "source": "bias_correction",
                "model_version": model_version,
                "note": "seasonal log bias applied to the raw forecast before the observation",
            }
        )
    db.insert_log(event["phase"], iso_date(event["issue_date"]), "issue", f"h={event['horizon']} target={target}")


def _persist_close(db, event, prediction_ids) -> None:
    target = iso_date(event["target_date"])
    prediction_id = prediction_ids[(target, int(event["horizon"]))]
    if event["horizon"] == 1:
        db.update_correction(prediction_id, event["bias_after"], event["observation_present"])
    if event["observation_present"]:
        db.insert_residual(
            {
                "prediction_id": prediction_id,
                "observed_value": event["observed"],
                "residual_raw": event["residual_raw"],
                "residual_corrected": event["residual_corrected"],
                "abs_raw": None if event["residual_raw"] is None else abs(event["residual_raw"]),
                "abs_corrected": None if event["residual_corrected"] is None else abs(event["residual_corrected"]),
            }
        )
    db.insert_log(event["phase"], target, "close", f"h={event['horizon']} observed={event['observation_present']}")


def _persist_admit(db, event, model_version) -> None:
    obs_time = iso_date(event["date"])
    values = {
        "discharge": event["discharge"],
        "prcp": event["prcp"],
        "pet_gleam": event["pet_gleam"],
        "aet_gleam": event["aet_gleam"],
        "sm_lvl1": event["sm_lvl1"],
    }
    for field, variable, unit, support, provenance in OBSERVATION_FIELDS:
        value = values[field]
        if value is None:
            db.insert_log(event["phase"], obs_time, "missing_observation", variable)
            continue
        inserted = db.insert_observation(
            {
                "phase": event["phase"],
                "source": "camels_ind",
                "variable": variable,
                "obs_time": obs_time,
                "value": value,
                "unit": unit,
                "spatial_support": support,
                "provenance": provenance,
            }
        )
        if not inserted:
            raise RuntimeError(f"Duplicate observation {variable} at {obs_time}")
    if event["discharge"] is not None:
        db.insert_state(
            {
                "phase": event["phase"],
                "state_time": obs_time,
                "kind": "observed",
                "variable": "discharge",
                "value": event["discharge"],
                "unit": UNITS["discharge"],
                "source": "camels_ind",
                "model_version": None,
                "note": "gauge observation admitted by the replay clock",
            }
        )
    scene = event.get("scene")
    if scene is not None:
        db.insert_scene(
            {
                "scene_id": str(scene["scene_id"]),
                "acquired_time": str(scene["acquired_time"]),
                "orbit_pass": None if _missing(scene.get("orbit_pass")) else str(scene["orbit_pass"]),
                "vv_mean_db": _optional_float(scene.get("vv_mean_db")),
                "vh_mean_db": _optional_float(scene.get("vh_mean_db")),
                "water_fraction": _optional_float(scene.get("water_fraction")),
                "inundated_km2": _optional_float(scene.get("inundated_km2")),
                "permanent_water_fraction": _optional_float(scene.get("permanent_water_fraction")),
                "slope_mask_max_deg": _optional_float(scene.get("slope_mask_max_deg")),
                "vv_drop_db": _optional_float(scene.get("vv_drop_db")),
                "provenance": str(scene.get("provenance", "cached scene table")),
            }
        )
    if event["water_fraction"] is not None:
        db.insert_state(
            {
                "phase": event["phase"],
                "state_time": obs_time,
                "kind": "derived",
                "variable": "water_fraction",
                "value": event["water_fraction"],
                "unit": "fraction",
                "source": event["scene_id"] or "satellite",
                "model_version": model_version,
                "note": f"age_days={event['satellite_age_days']}",
            }
        )
    db.insert_log(event["phase"], obs_time, "admit", "daily catchment observations")


def _month(iso: str) -> int:
    return int(iso[5:7])


def _missing(value) -> bool:
    try:
        return value is None or value != value
    except TypeError:
        return False


def _optional_float(value):
    if _missing(value):
        return None
    return float(value)
