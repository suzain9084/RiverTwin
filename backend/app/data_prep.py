"""Load and clean the Gomlai rainfall and river-flow record."""

from __future__ import annotations

import csv
from datetime import date, datetime

import numpy as np

from backend.app.config import DATA, GAUGE_ID


def _parse_date(year: str, month: str, day: str) -> date:
    return date(int(year), int(month), int(day))


def load_flow() -> tuple[list[date], np.ndarray]:
    path = DATA / "streamflow_timeseries" / "streamflow_observed.csv"
    dates: list[date] = []
    values: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        column = header.index(GAUGE_ID)
        for row in reader:
            dates.append(_parse_date(row[0], row[1], row[2]))
            raw = row[column]
            values.append(np.nan if raw == "" else float(raw))
    return dates, np.asarray(values, dtype=float)


def load_rain(dates: list[date]) -> np.ndarray:
    path = DATA / "catchment_mean_forcings" / f"{int(GAUGE_ID):05d}.csv"
    by_day: dict[date, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            day = _parse_date(row["year"], row["month"], row["day"])
            raw = row["prcp(mm/day)"]
            by_day[day] = np.nan if raw == "" else float(raw)
    rain = np.array([by_day.get(day, np.nan) for day in dates], dtype=float)
    if np.isnan(rain).mean() > 0.01:
        raise RuntimeError("Gomlai rainfall record is missing more than 1% of days.")
    # IMD rainfall is a complete grid. A rare blank becomes 0 so one hole cannot drop a year.
    return np.where(np.isnan(rain), 0.0, rain)


def load_gauge_meta() -> dict:
    names = DATA / "attributes_csv" / "camels_ind_name.csv"
    topo = DATA / "attributes_csv" / "camels_ind_topo.csv"
    name_row = next(row for row in csv.DictReader(names.open(encoding="utf-8")) if row["gauge_id"] == GAUGE_ID)
    topo_row = next(row for row in csv.DictReader(topo.open(encoding="utf-8")) if row["gauge_id"] == GAUGE_ID)
    return {
        "id": GAUGE_ID,
        "name": name_row["cwc_site_name"],
        "river": name_row["cwc_river"],
        "basin": name_row["river_basin"],
        "lat": round(float(topo_row["ghi_lat"]), 5),
        "lon": round(float(topo_row["ghi_lon"]), 5),
        "area_km2": round(float(topo_row["ghi_area"]), 1),
    }


def clean_flow(values: np.ndarray) -> np.ndarray:
    """Apply the four cleaning rules from the project method.

    Negative flow is removed. A one-day spike that is far above the surrounding
    week and both neighbours is treated as a sensor error. Real flood peaks stay,
    because their neighbouring days are also high. Gaps of 1–3 days are filled
    by straight-line interpolation. Longer gaps stay missing.
    """
    flow = values.astype(float).copy()
    flow[flow < 0] = np.nan
    for index in range(1, len(flow) - 1):
        if not np.isfinite(flow[index]):
            continue
        neighbours = np.concatenate([flow[max(0, index - 3) : index], flow[index + 1 : index + 4]])
        neighbours = neighbours[np.isfinite(neighbours)]
        if neighbours.size < 4:
            continue
        median = float(np.median(neighbours))
        left, right = flow[index - 1], flow[index + 1]
        limit = max(median * 8.0, median + 4000.0)
        isolated = np.isfinite(left) and np.isfinite(right) and left < 0.25 * flow[index] and right < 0.25 * flow[index]
        if flow[index] > limit and isolated:
            flow[index] = np.nan

    index = 0
    while index < len(flow):
        if np.isfinite(flow[index]):
            index += 1
            continue
        end = index
        while end < len(flow) and not np.isfinite(flow[end]):
            end += 1
        gap = end - index
        left_ok = index > 0 and np.isfinite(flow[index - 1])
        right_ok = end < len(flow) and np.isfinite(flow[end])
        if 1 <= gap <= 3 and left_ok and right_ok:
            left, right = flow[index - 1], flow[end]
            for step in range(gap):
                flow[index + step] = left + (right - left) * (step + 1) / (gap + 1)
        index = end
    return flow


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    cumsum = np.cumsum(np.where(np.isnan(values), 0.0, values))
    count = np.cumsum(np.isfinite(values).astype(int))
    for index in range(window - 1, len(values)):
        start = index - window
        total = cumsum[index] - (cumsum[start] if start >= 0 else 0.0)
        seen = count[index] - (count[start] if start >= 0 else 0)
        if seen == window:
            out[index] = total
    return out


def day_of_year_features(dates: list[date]) -> np.ndarray:
    features = np.zeros((len(dates), 2), dtype=float)
    for index, day in enumerate(dates):
        doy = int(day.strftime("%j"))
        angle = 2 * np.pi * doy / 366.0
        features[index, 0] = np.sin(angle)
        features[index, 1] = np.cos(angle)
    return features


def year_mask(dates: list[date], start_year: int, end_year: int) -> np.ndarray:
    return np.array([start_year <= day.year <= end_year for day in dates])


def prepare() -> dict:
    dates, raw_flow = load_flow()
    rain = load_rain(dates)
    flow = clean_flow(raw_flow)
    rain_1 = rain.copy()
    rain_3 = rolling_sum(rain, 3)
    rain_7 = rolling_sum(rain, 7)
    calendar = day_of_year_features(dates)
    return {
        "dates": dates,
        "flow": flow,
        "raw_flow": raw_flow,
        "rain": rain,
        "rain_1": rain_1,
        "rain_3": rain_3,
        "rain_7": rain_7,
        "calendar": calendar,
        "meta": load_gauge_meta(),
    }


def iso(day: date) -> str:
    return day.isoformat()


def parse_iso(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()
