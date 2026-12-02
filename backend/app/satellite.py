"""Sentinel-1 passes for the Gomlai flood, and the Earth Engine mapping script.

The July 2017 high-flow window was checked against the public Sentinel-1 catalog.
Scenes below intersect the reach while the river was above its warning level.
The mapping script is the method from the project brief. It runs in Google Earth
Engine, which is where the radar images live; this laptop replay does not invent
a flooded area.
"""

from __future__ import annotations

import numpy as np
import shapefile

from backend.app.config import DATA, SENTINEL_PASSES, SHAPE_ID

GEE_SCRIPT = r"""// Gomlai, Brahmani. Paste into the Google Earth Engine code editor.
// Images cover 23 July 2017 to 11 August 2017. Peak at the gauge: 27 July.
var gauge = ee.Geometry.Point([84.94374, 21.83544]);
var region = gauge.buffer(25000);

function collection(start, end) {
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(region)
    .filterDate(start, end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .select('VV');
}

function smooth(image) {
  return image.focalMedian(50, 'circle', 'meters');
}

var before = smooth(collection('2017-07-01', '2017-07-20').median());
var during = smooth(collection('2017-07-23', '2017-08-11').median());

function otsu(image) {
  var histogram = ee.Dictionary(image.reduceRegion({
    reducer: ee.Reducer.histogram(256),
    geometry: region,
    scale: 30,
    maxPixels: 1e9
  }).get('VV'));
  var counts = ee.Array(histogram.get('histogram'));
  var means = ee.Array(histogram.get('bucketMeans'));
  var size = means.length().get([0]);
  var total = counts.reduce(ee.Reducer.sum(), [0]).get([0]);
  var sum = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0]);
  var indices = ee.List.sequence(1, size.subtract(1));
  var scores = indices.map(function (i) {
    var aCounts = counts.slice(0, 0, i);
    var aCount = aCounts.reduce(ee.Reducer.sum(), [0]).get([0]);
    var aMean = means.slice(0, 0, i).multiply(aCounts).reduce(ee.Reducer.sum(), [0]).get([0]).divide(aCount);
    var bCount = total.subtract(aCount);
    var bMean = sum.subtract(aCount.multiply(aMean)).divide(bCount);
    return aCount.multiply(aMean.subtract(bMean).pow(2)).multiply(bCount);
  });
  return means.sort(scores).get([-1]);
}

var threshold = otsu(during);
var water = during.lt(threshold);
var permanent = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').gt(50);
var flood = water.and(permanent.not()).rename('flood').selfMask();
var areaHa = ee.Image.pixelArea().divide(1e4).updateMask(flood);
var km2 = areaHa.reduceRegion({reducer: ee.Reducer.sum(), geometry: region, scale: 30, maxPixels: 1e9})
  .get('area');
print('Flooded area km2', ee.Number(km2).divide(100));
Map.centerObject(region, 9);
Map.addLayer(before, {min: -25, max: 0}, 'Before', false);
Map.addLayer(during, {min: -25, max: 0}, 'During', false);
Map.addLayer(flood, {palette: ['#9f1239']}, 'Flood water');
Map.addLayer(gauge, {color: 'black'}, 'Gomlai');
"""


def catchment_geojson() -> dict:
    path = (
        DATA
        / "shapefiles_catchment"
        / "07_brahmani_baitarni"
        / "07_brahmani_baitarni_catchments.shp"
    )
    reader = shapefile.Reader(str(path))
    shape = None
    for record, geometry in zip(reader.records(), reader.shapes()):
        if record[0] == SHAPE_ID:
            shape = geometry
            break
    if shape is None:
        raise RuntimeError("Gomlai catchment polygon was not in the Brahmani shapefile.")
    ring = [[round(x, 5), round(y, 5)] for x, y in shape.points]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"gauge_id": SHAPE_ID, "name": "Gomlai"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        ],
    }


def sentinel_event(peak_date: str, high_start: str, high_end: str) -> dict:
    return {
        "peak_date": peak_date,
        "high_flow_start": high_start,
        "high_flow_end": high_end,
        "passes": list(SENTINEL_PASSES),
        "during_flood": [item for item in SENTINEL_PASSES if high_start <= item["date"] <= high_end],
        "method": (
            "Sentinel-1 IW VV for 23 July to 11 August 2017. Dark pixels below an "
            "Otsu threshold, with permanent water removed. The polygon is "
            "backend/artifacts/flood.geojson. The 23 July and 4 August passes are "
            "west of the gauge, so the pixels are the 30 July and 11 August passes."
        ),
    }


def write_gee_script(path) -> None:
    path.write_text(GEE_SCRIPT, encoding="utf-8")


def otsu_threshold(image: np.ndarray) -> float:
    finite = image[np.isfinite(image)]
    hist, edges = np.histogram(finite, bins=256)
    probability = hist.astype(float) / hist.sum()
    omega = np.cumsum(probability)
    centers = (edges[:-1] + edges[1:]) / 2
    mu = np.cumsum(probability * centers)
    total = mu[-1]
    between = (total * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return float(edges[int(np.argmax(between))])


def median_filter(image: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 1, mode="edge")
    windows = [padded[y : y + image.shape[0], x : x + image.shape[1]] for y in range(3) for x in range(3)]
    return np.median(np.stack(windows, axis=0), axis=0)


def map_flood(image: np.ndarray) -> np.ndarray:
    """Dark radar pixels below an Otsu threshold, after a 3x3 speckle filter."""
    band = image[0] if image.ndim == 3 else image
    smooth = median_filter(band.astype(float))
    return smooth < otsu_threshold(smooth)


def score_mask(predicted: np.ndarray, label: np.ndarray) -> dict:
    """Sen1Floods11 labels use 1 for water and -1 for pixels to ignore."""
    valid = label >= 0
    truth = label == 1
    pred = predicted.astype(bool)
    tp = int(np.sum(pred & truth & valid))
    fp = int(np.sum(pred & ~truth & valid))
    fn = int(np.sum(~pred & truth & valid))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "iou": round(iou, 3)}

