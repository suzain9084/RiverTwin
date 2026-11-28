"""Load the Gomlai catchment from the local CAMELS-IND files.

Gauge identifiers in the source files are not zero-padded consistently.
This loader returns one canonical id and one daily table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from config.settings import Settings

FORCING_COLUMNS = {
    "prcp(mm/day)": "prcp",
    "tmax(C)": "tmax",
    "tmin(C)": "tmin",
    "tavg(C)": "tavg",
    "srad_lw(w/m2)": "srad_lw",
    "srad_sw(w/m2)": "srad_sw",
    "wind_u(m/s)": "wind_u",
    "wind_v(m/s)": "wind_v",
    "wind(m/s)": "wind",
    "rel_hum(%)": "rel_hum",
    "pet(mm/day)": "pet_singer",
    "pet_gleam(mm/day)": "pet_gleam",
    "aet_gleam(mm/day)": "aet_gleam",
    "evap_canopy(mm/day)": "evap_canopy",
    "evap_surface(mm/day)": "evap_surface",
    "sm_lvl1(kg/m2)": "sm_lvl1",
    "sm_lvl2(kg/m2)": "sm_lvl2",
    "sm_lvl3(kg/m2)": "sm_lvl3",
    "sm_lvl4(kg/m2)": "sm_lvl4",
}

# Columns the twin actually uses. pet_singer is loaded so its gap can be
# verified, then left out of the model.
USED_FORCINGS = (
    "prcp",
    "tmax",
    "tmin",
    "pet_gleam",
    "aet_gleam",
    "sm_lvl1",
    "sm_lvl2",
    "sm_lvl3",
    "sm_lvl4",
)

ATTRIBUTE_FILES = (
    "name",
    "topo",
    "clim",
    "hydro",
    "land",
    "soil",
    "geol",
    "anth",
)

UNITS = {
    "prcp": "mm/day",
    "tmax": "degC",
    "tmin": "degC",
    "tavg": "degC",
    "pet_singer": "mm/day",
    "pet_gleam": "mm/day",
    "aet_gleam": "mm/day",
    "sm_lvl1": "kg/m2",
    "sm_lvl2": "kg/m2",
    "sm_lvl3": "kg/m2",
    "sm_lvl4": "kg/m2",
    "discharge": "m3/s",
}


def canonical_gauge_id(value) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return str(int(text)).zfill(5)


@dataclass
class GaugeBundle:
    gauge_id: str
    attributes: dict
    forcings: pd.DataFrame
    discharge: pd.Series

    @property
    def name(self) -> str:
        return str(self.attributes.get("cwc_site_name", self.gauge_id))

    @property
    def daily(self) -> pd.DataFrame:
        frame = self.forcings.copy()
        frame["discharge"] = self.discharge.reindex(frame.index)
        return frame


def load_gauge_bundle(settings: Settings) -> GaugeBundle:
    attributes = _load_attributes(settings)
    forcings = _load_forcings(settings)
    discharge = _load_discharge(settings, forcings.index)
    _check_calendar(forcings.index, settings)
    return GaugeBundle(
        gauge_id=settings.gauge_id,
        attributes=attributes,
        forcings=forcings,
        discharge=discharge,
    )


def discharge_gap_report(discharge: pd.Series) -> dict:
    missing = discharge.index[discharge.isna()]
    if len(missing) == 0:
        return {"n_missing": 0, "first": None, "last": None}
    return {
        "n_missing": int(len(missing)),
        "first": missing.min().strftime("%Y-%m-%d"),
        "last": missing.max().strftime("%Y-%m-%d"),
    }


def data_dictionary(bundle: GaugeBundle) -> dict:
    gap = discharge_gap_report(bundle.discharge)
    variables = []
    for name, unit in UNITS.items():
        role = "model_input" if name in USED_FORCINGS else "audit_only"
        if name == "discharge":
            role = "observed_outlet_state"
        if name == "pet_singer":
            role = "unused_incomplete"
        variables.append(
            {
                "name": name,
                "unit": unit,
                "spatial_support": "catchment_mean" if name != "discharge" else "gauge",
                "role": role,
            }
        )
    return {
        "gauge_id": bundle.gauge_id,
        "site_name": bundle.name,
        "source": "CAMELS-IND v2.2",
        "citation": "Mangukiya, N. K., and Sharma, A.: CAMELS-IND, ESSD, 2025.",
        "discharge_unit": "m3/s",
        "forcing_start": bundle.forcings.index.min().strftime("%Y-%m-%d"),
        "forcing_end": bundle.forcings.index.max().strftime("%Y-%m-%d"),
        "n_days": int(len(bundle.forcings)),
        "discharge_missing": gap,
        "variables": variables,
        "not_used": [
            "pet_singer is empty for all of 1980; pet_gleam is used instead",
            "lstm_pred_streamflow.csv is not an observation and is not a model input",
        ],
    }


def write_data_dictionary(bundle: GaugeBundle, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data_dictionary(bundle), indent=2), encoding="utf-8")


def _load_attributes(settings: Settings) -> dict:
    merged: dict = {"gauge_id": settings.gauge_id}
    found = False
    for name in ATTRIBUTE_FILES:
        path = settings.camels_root / "attributes_csv" / f"camels_ind_{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing attribute file: {path}")
        frame = pd.read_csv(path, dtype={"gauge_id": str})
        frame["gauge_id"] = frame["gauge_id"].map(canonical_gauge_id)
        rows = frame.loc[frame["gauge_id"] == settings.gauge_id]
        if rows.empty:
            raise LookupError(f"Gauge {settings.gauge_id} not found in {path.name}")
        found = True
        row = rows.iloc[0].to_dict()
        row.pop("gauge_id", None)
        merged.update(row)
    if not found:
        raise LookupError(settings.gauge_id)
    return merged


def _load_forcings(settings: Settings) -> pd.DataFrame:
    path = settings.camels_root / "catchment_mean_forcings" / f"{settings.gauge_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing forcing file: {path}")
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(
        {"year": frame["year"], "month": frame["month"], "day": frame["day"]}
    )
    frame = frame.set_index("date").sort_index()
    missing = [col for col in FORCING_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Forcing file is missing columns: {missing}")
    renamed = frame.rename(columns=FORCING_COLUMNS)[list(FORCING_COLUMNS.values())]
    renamed.index.name = "date"
    if renamed.index.has_duplicates:
        raise ValueError("Forcing dates are not unique")
    return renamed


def _load_discharge(settings: Settings, index: pd.DatetimeIndex) -> pd.Series:
    path = settings.camels_root / "streamflow_timeseries" / "streamflow_observed.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing discharge file: {path}")
    column = settings.streamflow_column
    frame = pd.read_csv(path, usecols=["year", "month", "day", column])
    frame["date"] = pd.to_datetime(
        {"year": frame["year"], "month": frame["month"], "day": frame["day"]}
    )
    series = frame.set_index("date")[column].sort_index().astype(float)
    series.name = "discharge"
    if series.index.has_duplicates:
        raise ValueError("Discharge dates are not unique")
    series = series.reindex(index)
    if series.isna().all():
        raise ValueError(f"No discharge values for column {column}")
    return series


def _check_calendar(index: pd.DatetimeIndex, settings: Settings) -> None:
    expected = pd.date_range(settings.series_start, settings.series_end, freq="D")
    if len(index) != len(expected) or not index.equals(expected):
        raise ValueError(
            f"Forcing calendar is {index.min().date()}–{index.max().date()} "
            f"({len(index)} days), expected {settings.series_start}–{settings.series_end} "
            f"({len(expected)} days)"
        )
