"""Checks for a cached Sentinel-1 scene table.

Classification parameters live in acquisition.gee_sentinel and are applied
on Earth Engine. This module only accepts or rejects a table that was
actually exported. It does not create water fractions.
"""

from __future__ import annotations

import pandas as pd

from acquisition.gee_sentinel import SCENE_COLUMNS, SLOPE_MASK_MAX_DEG, VV_DROP_DB


def validate_scene_table(scenes: pd.DataFrame) -> dict:
    if scenes.empty:
        return {"n_scenes": 0, "status": "no_scenes"}
    missing = [column for column in SCENE_COLUMNS if column not in scenes.columns]
    if missing:
        raise ValueError(f"Scene table is missing columns: {missing}")
    fractions = scenes["water_fraction"].dropna()
    if ((fractions < 0) | (fractions > 1)).any():
        raise ValueError("water_fraction must be between 0 and 1")
    slopes = scenes["slope_mask_max_deg"].dropna().unique()
    drops = scenes["vv_drop_db"].dropna().unique()
    return {
        "n_scenes": int(len(scenes)),
        "first": pd.to_datetime(scenes["acquired_time"]).min().strftime("%Y-%m-%d"),
        "last": pd.to_datetime(scenes["acquired_time"]).max().strftime("%Y-%m-%d"),
        "slope_mask_max_deg": [float(v) for v in slopes] or [SLOPE_MASK_MAX_DEG],
        "vv_drop_db": [float(v) for v in drops] or [VV_DROP_DB],
        "status": "cached_scenes",
    }
