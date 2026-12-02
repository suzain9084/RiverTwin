"""Train ridge, a temporal CNN, and a GRU for the 1, 2 and 3 day flow forecasts.

They see the same 14-day rainfall and flow window as the LSTM, and they are
scored on 2017–2018 the same way as “new reading only”: each day starts from
the gauge. The twin’s error correction is left on the LSTM.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from backend.app.config import ARTIFACTS, HORIZONS, TEST
from backend.app.data_prep import prepare
from backend.app.model import (
    FlowCNN,
    FlowGRU,
    feature_matrix,
    fit_scaler,
    make_tensors,
    predict_from_flow,
    predict_ridge,
    valid_issue_indices,
)
from backend.app.replay import _issue_days, score_block
from backend.app.train import fit_network, train_ridge
from backend.app.data_prep import year_mask
from backend.app.config import TRAIN, VAL


def _training_tensors(bundle: dict):
    features = feature_matrix(bundle)
    flow = bundle["flow"]
    train_rows = year_mask(bundle["dates"], *TRAIN)
    val_rows = year_mask(bundle["dates"], *VAL)
    means, stds = fit_scaler(features, np.where(train_rows)[0])
    train_idx = valid_issue_indices(features, flow, train_rows)
    val_idx = valid_issue_indices(features, flow, val_rows)
    inputs, targets = make_tensors(features, flow, train_idx, means, stds)
    val_inputs, val_targets = make_tensors(features, flow, val_idx, means, stds)
    return means, stds, inputs, targets, val_inputs, val_targets


def _forecasts(predict, issue_days) -> np.ndarray:
    out = np.full((len(issue_days), len(HORIZONS)), np.nan)
    for row, index in enumerate(issue_days):
        values = predict(index)
        if values is not None:
            out[row] = values
    return out


def _peak_error(dates, flow, issue_days, forecasts, peak_date: str) -> dict:
    by_issue = {index: row for row, index in enumerate(issue_days)}
    peak_index = next(index for index, day in enumerate(dates) if day.isoformat() == peak_date)
    issue = peak_index - 1
    row = by_issue.get(issue)
    forecast = None if row is None else float(forecasts[row, 0])
    observed = float(flow[peak_index])
    return {
        "peak_forecast": None if forecast is None or not np.isfinite(forecast) else round(forecast, 1),
        "peak_error": None if forecast is None or not np.isfinite(forecast) else round(observed - forecast, 1),
    }


def _from_replay(days: list[dict], peak_date: str) -> dict[str, dict]:
    """Peak error for the forecasts already stored in the replay."""
    by_date = {day["date"]: day for day in days}
    peak = by_date[peak_date]
    found = {}
    for name in ("persistence", "open_loop", "twin"):
        landing = (peak.get("landing") or {}).get(name) or {}
        value = landing.get("value")
        found[name] = {
            "peak_forecast": value,
            "peak_error": None if value is None or peak["flow"] is None else round(peak["flow"] - value, 1),
        }
    previous = None
    dates = sorted(by_date)
    if peak_date in dates:
        earlier = dates[dates.index(peak_date) - 1]
        previous = by_date[earlier]
    correction = (previous or {}).get("issued", {}) or {}
    correction = correction.get("correction")
    twin_value = found["twin"]["peak_forecast"]
    if correction is not None and twin_value is not None and peak["flow"] is not None:
        forecast = round(twin_value - correction, 1)
        found["update_only"] = {"peak_forecast": forecast, "peak_error": round(peak["flow"] - forecast, 1)}
    return found


def main() -> None:
    torch.manual_seed(7)
    np.random.seed(7)
    print("Cleaning Gomlai rainfall and flow...", flush=True)
    bundle = prepare()
    means, stds, inputs, targets, val_inputs, val_targets = _training_tensors(bundle)
    print(f"training rows {len(inputs)}  validation rows {len(val_inputs)}", flush=True)

    torch.manual_seed(7)
    gru = fit_network(FlowGRU(), inputs, targets, val_inputs, val_targets, "gru")
    torch.manual_seed(11)
    cnn = fit_network(FlowCNN(), inputs, targets, val_inputs, val_targets, "cnn")
    weight, bias, lam = train_ridge(inputs, targets, val_inputs, val_targets)

    flow = bundle["flow"]
    dates = bundle["dates"]
    issue_days = _issue_days(bundle, flow, *TEST)
    observed = {horizon: np.array([flow[index + horizon] for index in issue_days]) for horizon in HORIZONS}
    tables = {
        "ridge": _forecasts(lambda index: predict_ridge(weight, bias, bundle, flow, index, means, stds), issue_days),
        "cnn": _forecasts(lambda index: predict_from_flow(cnn, bundle, flow, index, means, stds), issue_days),
        "gru": _forecasts(lambda index: predict_from_flow(gru, bundle, flow, index, means, stds), issue_days),
    }
    metrics = {
        name: score_block(observed, {horizon: table[:, horizon - 1] for horizon in HORIZONS})
        for name, table in tables.items()
    }

    summary_path = ARTIFACTS / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    replay = json.loads((ARTIFACTS / "replay.json").read_text(encoding="utf-8"))
    peak_date = summary["flood"]["peak_date"]
    peaks = _from_replay(replay, peak_date)
    for name, table in tables.items():
        peaks[name] = _peak_error(dates, flow, issue_days, table, peak_date)
        summary["metrics"][name] = metrics[name]

    summary["peak_errors"] = peaks
    summary["extra_models"] = {
        "trained_on": "1980-01-01 to 2013-12-31",
        "validated_on": "2014-01-01 to 2016-12-31",
        "ridge_lambda": lam,
        "note": (
            "Ridge, the temporal CNN, and the GRU forecast 1, 2 and 3 days from the same "
            "14-day rainfall and flow window as the LSTM. Each day starts from the gauge. "
            "The twin is the LSTM plus the recent-error correction."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({"state": gru.state_dict(), "means": means.tolist(), "stds": stds.tolist()}, ARTIFACTS / "flow_gru.pt")
    torch.save({"state": cnn.state_dict(), "means": means.tolist(), "stds": stds.tolist()}, ARTIFACTS / "flow_cnn.pt")
    np.savez(ARTIFACTS / "flow_ridge.npz", weight=weight, bias=bias, means=means, stds=stds, lam=np.array([lam]))
    print(json.dumps(metrics, indent=2), flush=True)
    print(json.dumps(peaks, indent=2), flush=True)


if __name__ == "__main__":
    main()
