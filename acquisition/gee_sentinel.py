"""Sentinel-1 GRD acquisition through Google Earth Engine.

This module is the satellite branch. The hydrological twin does not import
it during a normal run. Scene statistics are reduced inside the catchment
polygon on the Earth Engine servers. Gauge discharge is never sent to a pixel.

Nothing in this file invents a scene. If Earth Engine is not authenticated,
acquire_scenes raises SatelliteUnavailable and the caller records that status.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SCENE_COLUMNS = (
    "scene_id",
    "acquired_time",
    "orbit_pass",
    "vv_mean_db",
    "vh_mean_db",
    "water_fraction",
    "inundated_km2",
    "permanent_water_fraction",
    "valid_fraction",
    "slope_mask_max_deg",
    "vv_drop_db",
    "provenance",
)

# Fixed before any scene is classified. Not tuned on the 2017 peak.
SLOPE_MASK_MAX_DEG = 15.0
VV_DROP_DB = 3.0
PERMANENT_WATER_OCCURRENCE = 50.0
DRY_MONTHS = (1, 2, 3, 4, 5)


class SatelliteUnavailable(RuntimeError):
    """Earth Engine cannot be used in this environment."""


def load_scene_cache(path: Path) -> pd.DataFrame:
    """Read a previously exported scene table. Missing file means no scenes."""
    if not path.exists():
        return pd.DataFrame(columns=SCENE_COLUMNS)
    frame = pd.read_csv(path)
    missing = [column for column in SCENE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Scene cache {path} is missing columns: {missing}")
    frame["acquired_time"] = pd.to_datetime(frame["acquired_time"])
    frame = frame.sort_values("acquired_time")
    if frame["scene_id"].duplicated().any():
        raise ValueError(f"Scene cache {path} contains duplicate scene ids")
    return frame[list(SCENE_COLUMNS)].reset_index(drop=True)


def acquire_scenes(geometry: dict, start: str, end: str, destination: Path) -> pd.DataFrame:
    """Classify Sentinel-1 scenes over the catchment and write a scene table.

    Water fraction is the share of valid pixels inside the polygon that are
    darker than the dry-season VV reference by VV_DROP_DB, below the slope
    mask, and below the permanent-water occurrence threshold.
    """
    try:
        import ee
    except ImportError as exc:
        raise SatelliteUnavailable(
            "earthengine-api is not installed. The hydro twin still runs."
        ) from exc
    try:
        ee.Initialize()
    except Exception as exc:
        raise SatelliteUnavailable(
            "Google Earth Engine is not authenticated. Run `earthengine authenticate` "
            "in this Python environment, then rerun `python main.py --gee`."
        ) from exc

    rings = geometry["polygon"]["rings"]
    polygon = ee.Geometry.Polygon(rings, proj="EPSG:4326", evenOdd=True)
    area_km2 = float(polygon.area(maxError=1).getInfo()) / 1e6

    dem = ee.Image("COPERNICUS/DEM/GLO30").select("DEM")
    slope = ee.Terrain.slope(dem)
    slope_ok = slope.lt(SLOPE_MASK_MAX_DEG)
    permanent = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("occurrence")
        .gte(PERMANENT_WATER_OCCURRENCE)
    )

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(polygon)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    size = int(collection.size().getInfo())
    if size == 0:
        destination.parent.mkdir(parents=True, exist_ok=True)
        empty = pd.DataFrame(columns=SCENE_COLUMNS)
        empty.to_csv(destination, index=False)
        return empty

    def per_scene(image):
        vv = image.select("VV").focal_median(radius=50, units="meters")
        vh = image.select("VH").focal_median(radius=50, units="meters")
        acquired = ee.Date(image.get("system:time_start"))
        reference = _dry_reference(collection, polygon, acquired, image.get("orbitProperties_pass"))
        reference_vv = reference.select("VV")
        darker = vv.lt(reference_vv.subtract(VV_DROP_DB))
        valid = slope_ok.And(vv.mask()).And(reference_vv.mask())
        flood = darker.And(valid).And(permanent.Not())
        stats = ee.Image.cat(
            [
                vv.rename("vv"),
                vh.rename("vh"),
                flood.rename("flood").updateMask(valid),
                permanent.rename("permanent").updateMask(valid),
                valid.rename("valid"),
            ]
        ).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=polygon,
            scale=30,
            maxPixels=1e9,
            tileScale=4,
        )
        return ee.Feature(
            None,
            {
                "scene_id": image.get("system:index"),
                "acquired_time": acquired.format("YYYY-MM-dd'T'HH:mm:ss'Z'"),
                "orbit_pass": image.get("orbitProperties_pass"),
                "vv_mean_db": stats.get("vv"),
                "vh_mean_db": stats.get("vh"),
                "water_fraction": stats.get("flood"),
                "permanent_water_fraction": stats.get("permanent"),
                "valid_fraction": stats.get("valid"),
            },
        )

    features = collection.map(per_scene).getInfo()["features"]
    rows = []
    for feature in features:
        props = feature["properties"]
        fraction = props.get("water_fraction")
        rows.append(
            {
                "scene_id": props.get("scene_id"),
                "acquired_time": props.get("acquired_time"),
                "orbit_pass": props.get("orbit_pass"),
                "vv_mean_db": props.get("vv_mean_db"),
                "vh_mean_db": props.get("vh_mean_db"),
                "water_fraction": fraction,
                "inundated_km2": _inundated_area(fraction, props.get("valid_fraction"), area_km2),
                "permanent_water_fraction": props.get("permanent_water_fraction"),
                "valid_fraction": props.get("valid_fraction"),
                "slope_mask_max_deg": SLOPE_MASK_MAX_DEG,
                "vv_drop_db": VV_DROP_DB,
                "provenance": "COPERNICUS/S1_GRD IW, focal median 50 m, dry-season VV reference, Copernicus DEM GLO-30 slope mask, JRC GSW occurrence",
            }
        )
    frame = pd.DataFrame(rows, columns=SCENE_COLUMNS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def _inundated_area(water_fraction, valid_fraction, area_km2: float):
    if water_fraction is None or valid_fraction is None:
        return None
    return float(water_fraction) * float(valid_fraction) * float(area_km2)


def _dry_reference(collection, polygon, acquired, orbit_pass):
    """Median VV from earlier dry-season scenes. The scene being classified is excluded."""
    import ee

    earlier = collection.filterDate(acquired.advance(-2, "year"), acquired).filter(
        ee.Filter.calendarRange(DRY_MONTHS[0], DRY_MONTHS[-1], "month")
    )
    same_orbit = earlier.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    fallback = ee.Image.constant(-8).rename("VV")
    reference = ee.Image(
        ee.Algorithms.If(
            same_orbit.size().gt(2),
            same_orbit.select("VV").median(),
            ee.Algorithms.If(earlier.size().gt(2), earlier.select("VV").median(), fallback),
        )
    )
    return reference.clip(polygon)
