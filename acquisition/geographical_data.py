"""Catchment polygon and gauge point from the CAMELS-IND shapefiles.

The basin outline shipped with the dataset has no useful attributes.
River centerlines are not in this bundle, so the map does not invent one.
"""

from __future__ import annotations

import json
from pathlib import Path

import shapefile

from acquisition.camels_loader import canonical_gauge_id
from config.settings import Settings


def load_catchment_geometry(settings: Settings, attributes: dict) -> dict:
    polygon = _read_polygon(settings.catchment_shp, settings.gauge_id)
    point = _read_point(settings.station_shp, settings.gauge_id)
    if point is None:
        point = [float(attributes["ghi_lon"]), float(attributes["ghi_lat"])]
    return {
        "gauge_id": settings.gauge_id,
        "crs": "EPSG:4326",
        "polygon": polygon,
        "gauge_point": point,
        "source": str(settings.catchment_shp),
    }


def write_geojson(geometry: dict, path: Path, max_ring_points: int = 8000) -> dict:
    display = {
        "type": "FeatureCollection",
        "crs_note": "Coordinates are EPSG:4326 longitude, latitude.",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "gauge_id": geometry["gauge_id"],
                    "kind": "catchment",
                    "display_simplified": _ring_was_simplified(geometry["polygon"], max_ring_points),
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        _decimate(ring, max_ring_points) for ring in geometry["polygon"]["rings"]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"gauge_id": geometry["gauge_id"], "kind": "gauge"},
                "geometry": {"type": "Point", "coordinates": geometry["gauge_point"]},
            },
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(display), encoding="utf-8")
    return display


def _read_polygon(path: Path, gauge_id: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing catchment shapefile: {path}")
    reader = shapefile.Reader(str(path))
    fields = [field[0] for field in reader.fields[1:]]
    if "gauge_id" not in fields:
        raise ValueError(f"{path.name} has no gauge_id field: {fields}")
    gauge_index = fields.index("gauge_id")
    for record, shape in zip(reader.records(), reader.shapes()):
        if canonical_gauge_id(record[gauge_index]) != gauge_id:
            continue
        rings = _rings(shape)
        if not rings:
            raise ValueError(f"Gauge {gauge_id} has an empty polygon")
        return {
            "shape_type": int(shape.shapeType),
            "bbox": [float(v) for v in shape.bbox],
            "rings": rings,
            "n_points": int(sum(len(ring) for ring in rings)),
        }
    raise LookupError(f"Gauge {gauge_id} not found in {path}")


def _read_point(path: Path, gauge_id: str) -> list[float] | None:
    if not path.exists():
        return None
    reader = shapefile.Reader(str(path))
    fields = [field[0] for field in reader.fields[1:]]
    if "gauge_id" not in fields:
        return None
    gauge_index = fields.index("gauge_id")
    for record, shape in zip(reader.records(), reader.shapes()):
        if canonical_gauge_id(record[gauge_index]) != gauge_id:
            continue
        lon, lat = shape.points[0]
        return [float(lon), float(lat)]
    return None


def _rings(shape) -> list[list[list[float]]]:
    points = shape.points
    starts = list(shape.parts) + [len(points)]
    rings = []
    for start, end in zip(starts, starts[1:]):
        ring = [[float(lon), float(lat)] for lon, lat in points[start:end]]
        if len(ring) < 4:
            continue
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        rings.append(ring)
    return rings


def _decimate(ring: list[list[float]], max_points: int) -> list[list[float]]:
    if len(ring) <= max_points:
        return ring
    step = max(1, len(ring) // max_points)
    reduced = ring[:-1][::step]
    if reduced[-1] != ring[-2]:
        reduced.append(ring[-2])
    reduced.append(reduced[0])
    return reduced


def _ring_was_simplified(polygon: dict, max_points: int) -> bool:
    return any(len(ring) > max_points for ring in polygon["rings"])
