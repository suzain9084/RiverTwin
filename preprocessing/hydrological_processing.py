"""Quality checks for the daily catchment series.

The checks record problems. They do not fill missing discharge.
"""

from __future__ import annotations

import pandas as pd

from acquisition.camels_loader import USED_FORCINGS, GaugeBundle


def validate_bundle(bundle: GaugeBundle) -> dict:
    forcings = bundle.forcings
    discharge = bundle.discharge
    used = forcings[list(USED_FORCINGS)]
    negative_q = int((discharge.dropna() < 0).sum())
    if negative_q:
        raise ValueError(f"Discharge contains {negative_q} negative values")
    if forcings.index.has_duplicates or discharge.index.has_duplicates:
        raise ValueError("Duplicate timestamps")
    gap_index = discharge.index[discharge.isna()]
    outside = gap_index[(gap_index < "2019-02-01") | (gap_index > "2020-12-31")]
    singer_1980 = forcings.loc["1980-01-01":"1980-12-31", "pet_singer"]
    return {
        "n_days": int(len(forcings)),
        "used_forcing_nulls": {col: int(used[col].isna().sum()) for col in used.columns},
        "discharge_missing": int(discharge.isna().sum()),
        "discharge_missing_outside_known_gap": int(len(outside)),
        "pet_singer_missing_1980": int(singer_1980.isna().sum()),
        "discharge_min": float(discharge.min()),
        "discharge_max": float(discharge.max()),
    }


def training_high_flow_threshold(discharge: pd.Series, start: str, end: str, quantile: float) -> float:
    """Threshold from the training window only."""
    sample = discharge.loc[start:end].dropna()
    if sample.empty:
        raise ValueError("Training discharge is empty")
    return float(sample.quantile(quantile))
