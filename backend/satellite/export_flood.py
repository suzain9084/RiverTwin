"""Export the Gomlai flood polygon from Sentinel-1.

This is the method in gomlai_gee.js, run on Planetary Computer radar because
Earth Engine is not signed in here. VV is converted to decibels, smoothed,
split with Otsu, and permanent water (JRC occurrence above 50) is removed.
The composite covers 23 July to 11 August 2017. Passes on 23 July and 4 August
sit west of the gauge, so the pixels come from the passes in that window that
actually cover Gomlai: 30 July and 11 August.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import mapping, shape
from shapely.ops import transform as project_shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.satellite import median_filter, otsu_threshold  # noqa: E402

GAUGE_LON = 84.94374
GAUGE_LAT = 21.83544
BUFFER_M = 25000
CELL_M = 30
START = "2017-07-23"
END = "2017-08-11"
BEFORE = ("2017-07-01", "2017-07-20")
DST_CRS = "EPSG:32645"
ARTIFACT = ROOT / "backend" / "artifacts" / "flood.geojson"


def catalog():
    return pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )


def grid():
    x, y = transform("EPSG:4326", DST_CRS, [GAUGE_LON], [GAUGE_LAT])
    left = x[0] - BUFFER_M
    top = y[0] + BUFFER_M
    size = int(2 * BUFFER_M / CELL_M)
    dst_transform = Affine.translation(left, top) * Affine.scale(CELL_M, -CELL_M)
    return np.full((size, size), np.nan, dtype=np.float32), dst_transform


def read_onto(href: str, destination: np.ndarray, dst_transform) -> np.ndarray:
    layer = np.full(destination.shape, np.nan, dtype=np.float32)
    height, width = destination.shape
    west, south, east, north = array_bounds(height, width, dst_transform)
    with rasterio.open(href) as src:
        src_bounds = transform_bounds(DST_CRS, src.crs, west, south, east, north, densify_pts=21)
        window = from_bounds(*src_bounds, transform=src.transform)
        window = window.intersection(Window(0, 0, src.width, src.height))
        if window.width < 2 or window.height < 2:
            return layer
        factor = max(CELL_M / abs(src.res[0]), 1.0)
        out_shape = (max(2, int(window.height / factor)), max(2, int(window.width / factor)))
        data = src.read(1, window=window, out_shape=out_shape, resampling=Resampling.average, masked=True)
        data = np.asarray(data.filled(np.nan), dtype=np.float32)
        win_transform = src.window_transform(window) * Affine.scale(window.width / out_shape[1], window.height / out_shape[0])
        reproject(
            source=data,
            destination=layer,
            src_transform=win_transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=DST_CRS,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return layer


def blend(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = np.where(np.isfinite(left), left, right)
    both = np.isfinite(left) & np.isfinite(right)
    out = out.astype(np.float32, copy=True)
    out[both] = (left[both] + right[both]) / 2
    return out


def to_db(image: np.ndarray) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise RuntimeError("A radar scene had no pixels over the gauge.")
    if float(np.median(finite)) < 0:
        return image
    out = np.full(image.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(image) & (image > 0)
    out[valid] = 10.0 * np.log10(image[valid])
    return out


def scenes(cat, start: str, end: str):
    found = list(cat.search(collections=["sentinel-1-rtc"], bbox=[GAUGE_LON, GAUGE_LAT, GAUGE_LON, GAUGE_LAT], datetime=f"{start}/{end}").items())
    by_date: dict[str, list] = {}
    for item in found:
        by_date.setdefault(item.datetime.date().isoformat(), []).append(item)
    return by_date


def composite(cat, by_date, destination, dst_transform) -> list[str]:
    used = []
    stack = []
    for day in sorted(by_date):
        mosaic = None
        for item in by_date[day]:
            print(f"Reading {item.id}", flush=True)
            layer = read_onto(item.assets["vv"].href, destination, dst_transform)
            mosaic = layer if mosaic is None else blend(mosaic, layer)
        if mosaic is None or not np.isfinite(mosaic).any():
            continue
        stack.append(to_db(mosaic))
        used.append(day)
    if not stack:
        raise RuntimeError("No Sentinel-1 pixels covered the gauge.")
    return np.nanmedian(np.stack(stack, axis=0), axis=0).astype(np.float32), used


def permanent_water(cat, destination, dst_transform) -> np.ndarray:
    items = list(
        cat.search(
            collections=["jrc-gsw"],
            bbox=[GAUGE_LON - 0.3, GAUGE_LAT - 0.3, GAUGE_LON + 0.3, GAUGE_LAT + 0.3],
        ).items()
    )
    if not items or "occurrence" not in items[0].assets:
        raise RuntimeError("JRC surface-water occurrence was not on Planetary Computer.")
    occurrence = read_onto(items[0].assets["occurrence"].href, destination, dst_transform)
    return np.isfinite(occurrence) & (occurrence > 50)


def majority(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
    height, width = mask.shape
    count = np.zeros(mask.shape, dtype=np.uint8)
    for y in range(3):
        for x in range(3):
            count += padded[y : y + height, x : x + width]
    return count >= 5


def polygon(mask: np.ndarray, dst_transform):
    parts = []
    for geometry, value in shapes(mask.astype(np.uint8), mask=mask, transform=dst_transform):
        if int(value) != 1:
            continue
        part = shape(geometry)
        if not part.is_valid:
            part = part.buffer(0)
        if part.is_empty or part.area < 50_000:
            continue
        parts.append(part)
    if not parts:
        raise RuntimeError("The flood mask had no polygon above 0.05 km².")
    merged = unary_union(parts).simplify(60, preserve_topology=True)
    area_km2 = float(merged.area / 1e6)

    def _xy(x, y, z=None):
        lon, lat = transform(DST_CRS, "EPSG:4326", list(x), list(y))
        return lon, lat

    geographic = project_shape(_xy, merged)

    def round_coords(coords):
        if isinstance(coords[0], (float, int, np.floating)):
            return [round(float(coords[0]), 5), round(float(coords[1]), 5)]
        return [round_coords(part) for part in coords]

    geojson = mapping(geographic)
    geojson["coordinates"] = round_coords(geojson["coordinates"])
    return geojson, area_km2


def main() -> None:
    cat = catalog()
    destination, dst_transform = grid()
    during, used = composite(cat, scenes(cat, START, END), destination, dst_transform)
    print(f"Scenes in the composite: {', '.join(used)}", flush=True)
    smooth = median_filter(during)
    threshold = otsu_threshold(smooth)
    print(f"Otsu threshold {threshold:.2f} dB", flush=True)
    flood = majority((smooth < threshold) & np.isfinite(smooth) & ~permanent_water(cat, destination, dst_transform))
    geometry, area_km2 = polygon(flood, dst_transform)
    print(f"Flooded area {area_km2:.2f} km2", flush=True)
    properties = {
        "name": "Sentinel-1 flood water",
        "start": START,
        "end": END,
        "scenes": used,
        "area_km2": round(area_km2, 2),
        "threshold_db": round(threshold, 2),
        "gauge": [GAUGE_LON, GAUGE_LAT],
        "note": (
            "One water mask for 23 July to 11 August 2017, from Sentinel-1 RTC VV. "
            "Dark pixels below an Otsu threshold, with permanent water removed. "
            f"Passes that cover Gomlai in that window: {', '.join(used)}. "
            "The 23 July and 4 August passes are west of the gauge and are not in this polygon."
        ),
    }
    collection = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": properties, "geometry": geometry}],
    }
    ARTIFACT.write_text(json.dumps(collection), encoding="utf-8")
    summary_path = ROOT / "backend" / "artifacts" / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.setdefault("flood", {})["radar"] = properties
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {ARTIFACT}", flush=True)


if __name__ == "__main__":
    main()
