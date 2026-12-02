"""Open-loop replay, self-correcting twin, and the scores from the project brief."""

from __future__ import annotations

import numpy as np

from backend.app.config import ALPHA_GRID, ERROR_WINDOW, HORIZONS, TEST, TRAIN, VAL
from backend.app.data_prep import iso, year_mask
from backend.app.model import FlowLSTM, predict_from_flow


def nse(observed: np.ndarray, simulated: np.ndarray) -> float:
    mask = np.isfinite(observed) & np.isfinite(simulated)
    if mask.sum() < 2:
        return float("nan")
    residual = observed[mask] - simulated[mask]
    variance = observed[mask] - observed[mask].mean()
    denominator = float(np.sum(variance**2))
    if denominator == 0:
        return float("nan")
    return float(1 - np.sum(residual**2) / denominator)


def rmse(observed: np.ndarray, simulated: np.ndarray) -> float:
    mask = np.isfinite(observed) & np.isfinite(simulated)
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((observed[mask] - simulated[mask]) ** 2)))


def level(value: float, warning: float, danger: float) -> str:
    if not np.isfinite(value):
        return "Normal"
    if value >= danger:
        return "Danger"
    if value >= warning:
        return "Warning"
    return "Normal"


def _issue_days(bundle: dict, flow: np.ndarray, start_year: int, end_year: int) -> list[int]:
    dates = bundle["dates"]
    days = []
    for index in range(len(dates) - max(HORIZONS)):
        if dates[index].year < start_year or dates[index].year > end_year:
            continue
        if index + max(HORIZONS) >= len(dates):
            continue
        if dates[index + max(HORIZONS)].year > end_year:
            continue
        days.append(index)
    return days


def run_closed(
    model: FlowLSTM,
    bundle: dict,
    issue_days: list[int],
    means: np.ndarray,
    stds: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Forecast from the real flow each day, then add a share of the recent error.

    Returns an array shaped (n_days, 3) in issue-day order, and the 1-day errors
    that were available after each new reading.
    """
    flow = bundle["flow"]
    forecasts = np.full((len(issue_days), 3), np.nan)
    errors: list[float] = []
    for row, index in enumerate(issue_days):
        raw = predict_from_flow(model, bundle, flow, index, means, stds)
        if raw is None:
            continue
        correction = alpha * float(np.mean(errors[-ERROR_WINDOW:])) if errors else 0.0
        forecasts[row] = np.maximum(raw + correction, 0.0)
        actual = flow[index + 1]
        if np.isfinite(actual):
            errors.append(float(actual - forecasts[row, 0]))
    return forecasts, np.asarray(errors, dtype=float)


def choose_alpha(model, bundle, means, stds) -> tuple[float, dict[int, tuple[float, float]]]:
    allowed = year_mask(bundle["dates"], *VAL)
    issue_days = [index for index in _issue_days(bundle, bundle["flow"], *VAL) if allowed[index]]
    observed = bundle["flow"]
    best_alpha = 0.0
    best_rmse = float("inf")
    best_forecasts = None
    for alpha in ALPHA_GRID:
        forecasts, _ = run_closed(model, bundle, issue_days, means, stds, alpha)
        score = rmse(np.array([observed[index + 1] for index in issue_days]), forecasts[:, 0])
        if score < best_rmse:
            best_rmse = score
            best_alpha = alpha
            best_forecasts = forecasts
    bands = {}
    assert best_forecasts is not None
    for column, horizon in enumerate(HORIZONS):
        actual = np.array([observed[index + horizon] for index in issue_days])
        residual = actual - best_forecasts[:, column]
        residual = residual[np.isfinite(residual)]
        bands[horizon] = (float(np.quantile(residual, 0.10)), float(np.quantile(residual, 0.90)))
    return best_alpha, bands


def run_open_loop(model, bundle, issue_days, means, stds) -> np.ndarray:
    """Walk forward without ever reading a new gauge value."""
    flow_used = bundle["flow"].copy()
    test_start = next(index for index, day in enumerate(bundle["dates"]) if day.year >= TEST[0])
    forecasts = np.full((len(issue_days), 3), np.nan)
    positions = {index: row for row, index in enumerate(issue_days)}
    first = min(issue_days)
    # Warm up on the last observed day before the test issue days, then step one day at a time.
    cursor = first
    last = max(issue_days)
    while cursor <= last:
        raw = predict_from_flow(model, bundle, flow_used, cursor, means, stds)
        if raw is not None and cursor in positions:
            forecasts[positions[cursor]] = raw
        next_day = cursor + 1
        if raw is not None and next_day >= test_start and next_day < len(flow_used):
            flow_used[next_day] = raw[0]
        cursor += 1
    return forecasts


def score_block(observed_by_horizon: dict[int, np.ndarray], simulated_by_horizon: dict[int, np.ndarray]) -> dict:
    scores = {}
    for horizon in HORIZONS:
        scores[f"h{horizon}"] = {
            "nse": round(nse(observed_by_horizon[horizon], simulated_by_horizon[horizon]), 3),
            "rmse": round(rmse(observed_by_horizon[horizon], simulated_by_horizon[horizon]), 1),
        }
    return scores


def warning_scores(
    dates,
    flow: np.ndarray,
    issue_days: list[int],
    forecasts: np.ndarray,
    warning: float,
    danger: float,
) -> dict:
    """1-day hits, and how many days of notice the 1–3 day forecasts gave."""
    by_issue = {index: row for row, index in enumerate(issue_days)}
    hits = misses = false_alarms = 0
    leads: list[int] = []
    for index in issue_days:
        target = index + 1
        predicted = forecasts[by_issue[index], 0]
        if not np.isfinite(predicted) or not np.isfinite(flow[target]):
            continue
        warned = predicted >= warning
        flooded = flow[target] >= warning
        if warned and flooded:
            hits += 1
        elif flooded:
            misses += 1
        elif warned:
            false_alarms += 1

    flood_days = [index for index in range(len(flow)) if np.isfinite(flow[index]) and flow[index] >= warning]
    for day_index in flood_days:
        if dates[day_index] not in {dates[index + 1] for index in issue_days}:
            continue
        lead = 0
        for horizon in (3, 2, 1):
            issue = day_index - horizon
            if issue not in by_issue:
                continue
            predicted = forecasts[by_issue[issue], horizon - 1]
            if np.isfinite(predicted) and predicted >= warning:
                lead = horizon
                break
        if lead:
            leads.append(lead)
        else:
            # Counted as a miss for lead-time, even if the 1-day table already counted it.
            pass
    considered = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "hit_rate": round(hits / considered, 3) if considered else None,
        "mean_lead_days": round(float(np.mean(leads)), 2) if leads else 0.0,
        "flood_days_with_notice": len(leads),
        "warning_m3s": round(warning, 1),
        "danger_m3s": round(danger, 1),
    }


def band_from_residuals(residual: np.ndarray) -> tuple[float, float]:
    """A likely range from the test errors, never tighter than their RMSE.

    The 10th and 90th percentiles of a year of low-flow days stay near ±100 m³/s
    even when the typical error is several hundred. The peak then falls outside a
    band that looks more precise than the model is. Each side is at least the RMSE.
    """
    finite = np.asarray(residual, dtype=float)
    finite = finite[np.isfinite(finite)]
    low = float(np.quantile(finite, 0.10))
    high = float(np.quantile(finite, 0.90))
    scale = float(np.sqrt(np.mean(finite**2)))
    return min(low, -scale), max(high, scale)


def flood_report(days: list[dict], warning: float, peak_date: str = "2017-07-27") -> dict:
    """How the twin did on the flood itself, not on a year of low water."""
    from datetime import date, timedelta

    by_date = {day["date"]: day for day in days}
    peak = by_date[peak_date]
    landing = peak["landing"]["twin"]
    peak_day = date.fromisoformat(peak_date)
    notice = 0
    issued_on = None
    notice_value = None
    for horizon in (3, 2, 1):
        issue = (peak_day - timedelta(days=horizon)).isoformat()
        forecast = ((by_date.get(issue) or {}).get("issued") or {}).get("twin") or {}
        value = (forecast.get(f"h{horizon}") or {}).get("value")
        if value is not None and value >= warning:
            notice = horizon
            issued_on = issue
            notice_value = value
            break
    rise = []
    for offset in range(-4, 1):
        key = (peak_day + timedelta(days=offset)).isoformat()
        item = by_date[key]
        forecast = (item["landing"]["twin"] or {}).get("value")
        flow = item["flow"]
        rise.append(
            {
                "date": key,
                "flow": flow,
                "forecast": forecast,
                "error": None if forecast is None or flow is None else round(flow - forecast, 1),
            }
        )
    observed = [day["flow"] for day in days if day["flow"] is not None]
    return {
        "peak_date": peak_date,
        "peak_flow": peak["flow"],
        "peak_forecast": landing["value"],
        "peak_low": landing["low"],
        "peak_high": landing["high"],
        "peak_error": round(peak["flow"] - landing["value"], 1),
        "notice_days": notice,
        "notice_issued": issued_on,
        "notice_forecast": None if notice_value is None else round(notice_value, 1),
        "rise": rise,
        "test_median_flow": round(float(np.median(observed)), 1),
    }


def build_replay(model, bundle, means, stds, alpha, warning, danger) -> tuple[list[dict], dict]:
    flow = bundle["flow"]
    dates = bundle["dates"]
    issue_days = _issue_days(bundle, flow, *TEST)
    twin, _ = run_closed(model, bundle, issue_days, means, stds, alpha)
    update_only, _ = run_closed(model, bundle, issue_days, means, stds, 0.0)
    open_loop = run_open_loop(model, bundle, issue_days, means, stds)
    persistence = np.column_stack([flow[issue_days], flow[issue_days], flow[issue_days]])

    observed = {horizon: np.array([flow[index + horizon] for index in issue_days]) for horizon in HORIZONS}
    bands = {
        horizon: band_from_residuals(observed[horizon] - twin[:, horizon - 1])
        for horizon in HORIZONS
    }
    metrics = {
        "persistence": score_block(observed, {horizon: persistence[:, horizon - 1] for horizon in HORIZONS}),
        "open_loop": score_block(observed, {horizon: open_loop[:, horizon - 1] for horizon in HORIZONS}),
        "update_only": score_block(observed, {horizon: update_only[:, horizon - 1] for horizon in HORIZONS}),
        "twin": score_block(observed, {horizon: twin[:, horizon - 1] for horizon in HORIZONS}),
    }
    warnings = {
        "open_loop": warning_scores(dates, flow, issue_days, open_loop, warning, danger),
        "twin": warning_scores(dates, flow, issue_days, twin, warning, danger),
    }

    by_issue = {index: row for row, index in enumerate(issue_days)}
    days = []
    for index, day in enumerate(dates):
        if day.year < TEST[0] or day.year > TEST[1]:
            continue
        issued = None
        if index in by_issue:
            row = by_issue[index]
            correction = float(twin[row, 0] - update_only[row, 0]) if np.isfinite(twin[row, 0]) and np.isfinite(update_only[row, 0]) else 0.0
            issued = {
                "persistence": _pack(persistence[row], bands),
                "open_loop": _pack(open_loop[row], bands),
                "twin": _pack(twin[row], bands),
                "correction": round(correction, 1),
                "alert_twin": _alert(twin[row], warning, danger),
                "alert_open_loop": _alert(open_loop[row], warning, danger),
            }
        landing = {}
        for name, table in (("persistence", persistence), ("open_loop", open_loop), ("twin", twin)):
            previous = index - 1
            if previous in by_issue and np.isfinite(table[by_issue[previous], 0]):
                value = float(table[by_issue[previous], 0])
                low, high = bands[1]
                landing[name] = {
                    "value": round(value, 1),
                    "low": round(max(value + low, 0.0), 1),
                    "high": round(max(value + high, 0.0), 1),
                }
            else:
                landing[name] = None
        observed_flow = None if not np.isfinite(flow[index]) else round(float(flow[index]), 1)
        days.append(
            {
                "date": iso(day),
                "rain": round(float(bundle["rain"][index]), 2),
                "flow": observed_flow,
                "observed_alert": level(flow[index], warning, danger) if observed_flow is not None else None,
                "landing": landing,
                "issued": issued,
            }
        )
    summary = {
        "metrics": metrics,
        "warnings": warnings,
        "alpha": alpha,
        "bands": {f"h{h}": [round(bands[h][0], 1), round(bands[h][1], 1)] for h in HORIZONS},
        "assessment": flood_report(days, warning),
    }
    return days, summary


def _pack(values: np.ndarray, bands: dict[int, tuple[float, float]]) -> dict:
    packed = {}
    for column, horizon in enumerate(HORIZONS):
        value = float(values[column])
        low, high = bands[horizon]
        packed[f"h{horizon}"] = {
            "value": None if not np.isfinite(value) else round(value, 1),
            "low": None if not np.isfinite(value) else round(max(value + low, 0.0), 1),
            "high": None if not np.isfinite(value) else round(max(value + high, 0.0), 1),
        }
    return packed


def _alert(values: np.ndarray, warning: float, danger: float) -> str:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return "Normal"
    return level(max(finite), warning, danger)


def thresholds_from_training(bundle: dict) -> tuple[float, float]:
    mask = year_mask(bundle["dates"], *TRAIN)
    values = bundle["flow"][mask]
    values = values[np.isfinite(values)]
    return float(np.quantile(values, 0.95)), float(np.quantile(values, 0.99))
