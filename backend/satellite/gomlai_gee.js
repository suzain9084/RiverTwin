// Gomlai, Brahmani. Paste into the Google Earth Engine code editor.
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
