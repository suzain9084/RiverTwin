"""Static description of the Gomlai catchment.

Observed, derived, and predicted quantities are named here so later tables
do not blur them.
"""

from __future__ import annotations

import math

from acquisition.camels_loader import GaugeBundle


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if math.isfinite(number):
        return number
    return None


def physical_system_record(bundle: GaugeBundle, geometry: dict) -> dict:
    attributes = bundle.attributes
    return {
        "gauge_id": bundle.gauge_id,
        "name": str(attributes.get("cwc_site_name")),
        "river": str(attributes.get("cwc_river")),
        "basin": str(attributes.get("river_basin")),
        "lat": _number(attributes.get("ghi_lat")),
        "lon": _number(attributes.get("ghi_lon")),
        "area_km2": _number(attributes.get("ghi_area")),
        "cwc_area_km2": _number(attributes.get("cwc_area")),
        "elevation_m": {
            "mean": _number(attributes.get("elev_mean")),
            "min": _number(attributes.get("elev_min")),
            "max": _number(attributes.get("elev_max")),
            "gauge": _number(attributes.get("gauge_elevation")),
        },
        "slope_mean_deg": _number(attributes.get("slope_mean")),
        "annual_precipitation_mm": _number(attributes.get("p_mean_anum")),
        "q_mean_mm_per_day": _number(attributes.get("q_mean")),
        "baseflow_index": _number(attributes.get("bfi")),
        "water_frac": _number(attributes.get("water_frac")),
        "flooded_veg_frac": _number(attributes.get("flooded_veg_frac")),
        "crops_frac": _number(attributes.get("crops_frac")),
        "trees_frac": _number(attributes.get("trees_frac")),
        "num_dams": _number(attributes.get("num_dams")),
        "reservoir_index": _number(attributes.get("reservoir_index")),
        "directly_observed": [
            "catchment-mean precipitation, temperature, GLEAM PET and AET, IMDAA soil moisture",
            "gauge discharge at Gomlai, m3/s",
        ],
        "derived": [
            "antecedent precipitation index",
            "high-flow flag from the training-period discharge quantile",
            "Sentinel-1 catchment water fraction, when a scene table is present",
        ],
        "predicted": [
            "discharge one day ahead",
            "discharge three days ahead",
        ],
        "geometry": {
            "crs": geometry["crs"],
            "bbox": geometry["polygon"]["bbox"],
            "n_points": geometry["polygon"]["n_points"],
            "gauge_point": geometry["gauge_point"],
        },
        "limits": [
            "Middle Brahmani gauge, minimum elevation about 133 m, not the coastal delta.",
            "No river centerline is stored in the CAMELS-IND shapefiles used here.",
            "No water level or pixel flood label is in the local dataset.",
        ],
    }
