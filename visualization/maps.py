"""Map helpers for the dashboard. The polygon comes from the exported GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path


def load_geojson(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python main.py` so the catchment geometry is exported."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def gauge_coordinates(geojson: dict) -> list[float]:
    for feature in geojson["features"]:
        if feature["properties"].get("kind") == "gauge":
            return feature["geometry"]["coordinates"]
    raise LookupError("GeoJSON has no gauge point")
