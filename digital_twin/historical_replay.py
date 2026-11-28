"""Chronological forecast, observation, and correction cycle.

The function returns an event list. It writes nothing. Storage is a separate
step so tests can inspect the order: a forecast for day D is issued before
day D is read.
"""

from __future__ import annotations

import pandas as pd

from digital_twin.feedback_engine import SeasonalLogBias
from digital_twin.synchronization import assert_issue_is_causal, iso_date
from preprocessing.spatial_alignment import scene_calendar_day


def replay_cycle(
    raw_h1: pd.Series,
    discharge: pd.Series,
    forcings: pd.DataFrame,
    start: str,
    end: str,
    bias: SeasonalLogBias,
    phase: str,
    feature_frame: pd.DataFrame,
    raw_h3: pd.Series | None = None,
    feature_frame_h3: pd.DataFrame | None = None,
    scenes: pd.DataFrame | None = None,
    leave_open: bool = False,
) -> list[dict]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    events: list[dict] = []
    pending: dict[tuple[str, int], dict] = {}
    scene_by_date = _scenes_by_date(scenes)
    last_scene = None

    def issue(as_of: pd.Timestamp) -> None:
        _issue_one(as_of, 1, raw_h1, feature_frame, start_ts, end_ts, bias, phase, events, pending)
        if raw_h3 is not None and feature_frame_h3 is not None:
            _issue_one(as_of, 3, raw_h3, feature_frame_h3, start_ts, end_ts, bias, phase, events, pending)

    issue(start_ts - pd.Timedelta(days=1))
    for day in pd.date_range(start_ts, end_ts, freq="D"):
        for horizon in (1, 3):
            issued = pending.pop((iso_date(day), horizon), None)
            if issued is None:
                continue
            observed = _finite(discharge.loc[day]) if day in discharge.index else None
            if horizon == 1:
                before, after = bias.update(issued["raw"], observed, day)
            else:
                before, after = bias.snapshot(), bias.snapshot()
            residual_raw = None if observed is None else float(observed - issued["raw"])
            corrected = issued["corrected"]
            residual_corrected = None if observed is None or corrected is None else float(observed - corrected)
            events.append(
                {
                    "event": "close",
                    "phase": phase,
                    "target_date": day,
                    "horizon": horizon,
                    "raw": issued["raw"],
                    "corrected": corrected,
                    "observed": observed,
                    "residual_raw": residual_raw,
                    "residual_corrected": residual_corrected,
                    "season": bias.season(day),
                    "bias_before": before,
                    "bias_after": after,
                    "observation_present": observed is not None,
                }
            )
        forcing = forcings.loc[day]
        scene = scene_by_date.get(day)
        if scene is not None:
            last_scene = {"date": day, "row": scene}
        age = None if last_scene is None else float((day - last_scene["date"]).days)
        events.append(
            {
                "event": "admit",
                "phase": phase,
                "date": day,
                "discharge": _finite(discharge.loc[day]),
                "prcp": _finite(forcing["prcp"]),
                "pet_gleam": _finite(forcing["pet_gleam"]),
                "aet_gleam": _finite(forcing["aet_gleam"]),
                "sm_lvl1": _finite(forcing["sm_lvl1"]),
                "scene": None if scene is None else scene,
                "water_fraction": None if last_scene is None else float(last_scene["row"]["water_fraction"]),
                "inundated_km2": None if last_scene is None else float(last_scene["row"]["inundated_km2"]),
                "scene_id": None if last_scene is None else str(last_scene["row"]["scene_id"]),
                "satellite_age_days": age,
            }
        )
        issue(day)

    # Forecasts issued for dates that this phase never admits are not part of
    # the closed record. The final day can still leave the next forecast open.
    def _keep(event: dict) -> bool:
        if event["event"] != "issue":
            return True
        if _was_closed(event, events):
            return True
        if not leave_open:
            return False
        return pd.Timestamp(event["issue_date"]).normalize() == end_ts

    events[:] = [event for event in events if _keep(event)]
    return events


def daily_table(events: list[dict], discharge: pd.Series) -> pd.DataFrame:
    """One row per admitted day, with the one-day forecast that was closed that day."""
    closed = {
        iso_date(event["target_date"]): event
        for event in events
        if event["event"] == "close" and event["horizon"] == 1
    }
    closed_h3 = {
        iso_date(event["target_date"]): event
        for event in events
        if event["event"] == "close" and event["horizon"] == 3
    }
    rows = []
    for event in events:
        if event["event"] != "admit":
            continue
        key = iso_date(event["date"])
        forecast = closed.get(key)
        horizon3 = closed_h3.get(key)
        previous = event["date"] - pd.Timedelta(days=1)
        persistence = _finite(discharge.loc[previous]) if previous in discharge.index else None
        rows.append(
            {
                "date": key,
                "phase": event["phase"],
                "prcp": event["prcp"],
                "q_obs": event["discharge"],
                "q_raw": None if forecast is None else forecast["raw"],
                "q_corrected": None if forecast is None else forecast["corrected"],
                "q_persistence": persistence,
                "q_h3_raw": None if horizon3 is None else horizon3["raw"],
                "residual_raw": None if forecast is None else forecast["residual_raw"],
                "residual_corrected": None if forecast is None else forecast["residual_corrected"],
                "bias_monsoon": None if forecast is None else forecast["bias_after"]["monsoon"],
                "bias_other": None if forecast is None else forecast["bias_after"]["other"],
                "water_fraction": event["water_fraction"],
                "inundated_km2": event["inundated_km2"],
                "satellite_age_days": event["satellite_age_days"],
                "scene_id": event["scene_id"],
            }
        )
    return pd.DataFrame(rows)


def _issue_one(as_of, horizon, raw, frame, start, end, bias, phase, events, pending) -> None:
    target = as_of + pd.Timedelta(days=horizon)
    if target < start or target > end + pd.Timedelta(days=3):
        return
    if target not in raw.index or target not in frame.index:
        return
    row = frame.loc[target]
    latest = pd.Timestamp(row["latest_input_date"])
    assert_issue_is_causal(as_of, target, latest)
    # Forecasts issued for the phase window, plus a short open tail when the
    # caller keeps events whose targets fall after `end`.
    if target > end and horizon != 1 and horizon != 3:
        return
    corrected = bias.correct(float(raw.loc[target]), target) if horizon == 1 else None
    snap = bias.snapshot()
    event = {
        "event": "issue",
        "phase": phase,
        "issue_date": as_of,
        "target_date": target,
        "horizon": horizon,
        "raw": float(raw.loc[target]),
        "corrected": corrected,
        "feature_time": latest,
        "bias_monsoon": snap["monsoon"],
        "bias_other": snap["other"],
    }
    # A target outside the admitted window is kept only as an open forecast
    # when it is the immediate next horizon. Callers that do not want it
    # filter those events after the loop.
    events.append(event)
    pending[(iso_date(target), horizon)] = event


def _was_closed(issue_event: dict, events: list[dict]) -> bool:
    target = iso_date(issue_event["target_date"])
    horizon = issue_event["horizon"]
    return any(
        event["event"] == "close" and iso_date(event["target_date"]) == target and event["horizon"] == horizon
        for event in events
    )


def _scenes_by_date(scenes: pd.DataFrame | None) -> dict:
    if scenes is None or len(scenes) == 0:
        return {}
    frame = scenes.copy()
    frame["acquired_time"] = pd.to_datetime(frame["acquired_time"], utc=True)
    frame["scene_date"] = scene_calendar_day(frame["acquired_time"])
    frame = frame.sort_values("acquired_time")
    latest = frame.groupby("scene_date", as_index=False).tail(1)
    return {pd.Timestamp(row.scene_date): row._asdict() if hasattr(row, "_asdict") else row for row in ()} | {
        pd.Timestamp(record.scene_date): record._asdict()
        for record in latest.itertuples(index=False)
    }


def _finite(value):
    if value is None or pd.isna(value):
        return None
    return float(value)
