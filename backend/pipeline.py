"""Build the Gomlai twin: clean the record, train, replay, and write the dashboard files."""

from __future__ import annotations

import json

import numpy as np
import torch

from backend.app.config import ARTIFACTS
from backend.app.data_prep import iso, prepare
from backend.app.replay import build_replay, thresholds_from_training
from backend.app.satellite import catchment_geojson, sentinel_event, write_gee_script
from backend.app.train import train_model


def flood_window(bundle: dict, warning: float) -> dict:
    dates = bundle["dates"]
    flow = bundle["flow"]
    peak_index = None
    peak_value = -1.0
    for index, day in enumerate(dates):
        if day.year != 2017 or day.month not in (6, 7, 8, 9, 10):
            continue
        if np.isfinite(flow[index]) and flow[index] > peak_value:
            peak_value = float(flow[index])
            peak_index = index
    if peak_index is None:
        raise RuntimeError("No 2017 monsoon flow at Gomlai.")
    high = [
        index
        for index in range(len(dates))
        if abs((dates[index] - dates[peak_index]).days) <= 25 and np.isfinite(flow[index]) and flow[index] >= warning
    ]
    return {
        "peak_date": iso(dates[peak_index]),
        "peak_flow": round(peak_value, 1),
        "high_flow_start": iso(dates[min(high)]),
        "high_flow_end": iso(dates[max(high)]),
    }


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    print("Cleaning Gomlai rainfall and flow...", flush=True)
    bundle = prepare()
    warning, danger = thresholds_from_training(bundle)
    print(f"Warning {warning:.1f} m3/s   Danger {danger:.1f} m3/s", flush=True)
    model, means, stds = train_model(bundle)
    from backend.app.replay import choose_alpha

    alpha, _validation_bands = choose_alpha(model, bundle, means, stds)
    print(f"Self-correction share alpha {alpha}", flush=True)
    days, scores = build_replay(model, bundle, means, stds, alpha, warning, danger)
    event = flood_window(bundle, warning)
    satellite = sentinel_event(event["peak_date"], event["high_flow_start"], event["high_flow_end"])
    write_gee_script(ARTIFACTS.parent / "satellite" / "gomlai_gee.js")

    meta = bundle["meta"]
    summary = {
        "gauge": meta,
        "splits": {
            "train": "1980-01-01 to 2013-12-31",
            "validation": "2014-01-01 to 2016-12-31",
            "test": "2017-01-01 to 2018-12-31",
        },
        "thresholds": {"warning": round(warning, 1), "danger": round(danger, 1)},
        "alpha": alpha,
        "bands": scores["bands"],
        "metrics": scores["metrics"],
        "warnings": scores["warnings"],
        "flood": {**event, "sentinel": satellite, "assessment": scores["assessment"]},
        "note": (
            "The replay stops at the end of 2018. In this CAMELS-IND extract, "
            "Gomlai has almost no observed flow in the 2019 and 2020 monsoons."
        ),
    }
    flood_path = ARTIFACTS / "flood.geojson"
    if flood_path.exists():
        features = json.loads(flood_path.read_text(encoding="utf-8")).get("features") or []
        if features:
            summary["flood"]["radar"] = features[0].get("properties")
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ARTIFACTS / "replay.json").write_text(json.dumps(days), encoding="utf-8")
    (ARTIFACTS / "catchment.geojson").write_text(json.dumps(catchment_geojson()), encoding="utf-8")
    torch.save(
        {"state": model.state_dict(), "means": means.tolist(), "stds": stds.tolist(), "alpha": alpha},
        ARTIFACTS / "gomlai_lstm.pt",
    )
    print(json.dumps(scores["metrics"], indent=2), flush=True)
    print(json.dumps(scores["warnings"], indent=2), flush=True)
    print(f"Peak {event['peak_date']} {event['peak_flow']} m3/s", flush=True)
    print(f"Wrote {ARTIFACTS}", flush=True)


if __name__ == "__main__":
    main()
