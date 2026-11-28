"""Join intermittent satellite scenes onto the daily catchment clock.

Hydrological values stay catchment- or gauge-scale. A scene contributes a
catchment water fraction on its acquisition date. Between scenes the fraction
is carried forward and marked with its age. Discharge is not written onto pixels.
"""

from __future__ import annotations

import pandas as pd


def scene_calendar_day(acquired) -> pd.Series:
    """UTC calendar date of an acquisition, as a timezone-naive midnight."""
    parsed = pd.to_datetime(acquired, utc=True)
    return pd.to_datetime(parsed.dt.strftime("%Y-%m-%d"))


def attach_satellite_clock(days: pd.DatetimeIndex, scenes: pd.DataFrame) -> pd.DataFrame:
    index = pd.DatetimeIndex(days).normalize()
    out = pd.DataFrame(index=index)
    out.index.name = "date"
    out["water_fraction"] = pd.Series(float("nan"), index=index, dtype=float)
    out["inundated_km2"] = pd.Series(float("nan"), index=index, dtype=float)
    out["scene_id"] = pd.Series(pd.NA, index=index, dtype="object")
    out["satellite_age_days"] = pd.Series(float("nan"), index=index, dtype=float)
    if scenes is None or len(scenes) == 0:
        return out

    ordered = scenes.copy()
    ordered["acquired_time"] = pd.to_datetime(ordered["acquired_time"], utc=True)
    ordered["scene_date"] = scene_calendar_day(ordered["acquired_time"])
    ordered = ordered.sort_values(["scene_date", "acquired_time"])
    latest = ordered.groupby("scene_date", as_index=False).tail(1)
    by_date = {pd.Timestamp(row.scene_date): row for row in latest.itertuples(index=False)}

    last_date = None
    last_row = None
    for day in index:
        if day in by_date:
            last_row = by_date[day]
            last_date = day
        if last_row is None:
            continue
        out.at[day, "water_fraction"] = float(last_row.water_fraction)
        out.at[day, "inundated_km2"] = float(last_row.inundated_km2)
        out.at[day, "scene_id"] = str(last_row.scene_id)
        out.at[day, "satellite_age_days"] = float((day - last_date).days)
    return out
