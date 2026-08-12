// ============================================================================
// FAISALABAD 2025 FLOOD DASHBOARD 

// ============================================================================
// 1. USER SETTINGS
// ============================================================================

var preStart = '2025-04-01';
var preEnd = '2025-06-25';
var floodStart = '2025-07-10';
var floodEnd = '2025-07-25';

var vhDropThresholdDb = -3;
var maximumSlopeDegrees = 8;
var minimumConnectedPixels = 5;
var closingRadiusMeters = 60;
var samplesPerClass = 1500;
var numberOfTrees = 80; // reduced from 200 — 200 trees recomputed live on every map tile was likely causing the "internal error" tile failures
var numFolds = 8; // paper uses 10; 8 is used here since Faisalabad's domain is smaller than Teplica's


// ============================================================================
// 2. LOAD FAISALABAD BOUNDARY
// ============================================================================

var faisalabad = ee.FeatureCollection('projects/ee-usman47/assets/Faisalabad');
var aoi = faisalabad.geometry().dissolve(ee.ErrorMargin(30));


// ============================================================================
// 3. SENTINEL-1 SAR FLOOD DETECTION
// ============================================================================

function getS1Collection(startDate, endDate) {
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select('VH');
}

var beforeS1 = getS1Collection(preStart, preEnd);
var floodS1 = getS1Collection(floodStart, floodEnd);

function smoothSpeckle(image) {
  return image.focal_median(30, 'circle', 'meters');
}

var beforeMedian = beforeS1.map(smoothSpeckle).median().clip(aoi);
var floodMin = floodS1.map(smoothSpeckle).min().clip(aoi);

// vhDrop is kept as its own band: negative values = backscatter dropped
// (likely water). Its MAGNITUDE, within the flooded area, is later used
// as a proxy for relative depth, since stronger drops in radar return
// tend to correspond to smoother, deeper open water.
var vhDrop = floodMin.subtract(beforeMedian).rename('vh_drop');

// Faisalabad has an extensive irrigation canal network. The previous
// version (JRC seasonality + WorldCover water class) still missed real
// segments of it. Switched to JRC's max_extent band (any pixel EVER
// observed as water, much more permissive than seasonality) combined
// with WorldCover, then dilated by 20m to cover the narrow canal edges
// that mixed 10-30m pixels blur out entirely.
var worldCoverForWaterMask = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
// max_extent (previous version) was too aggressive — it flags a pixel as
// permanent water if it was EVER seen as water even once across the whole
// historical record, which ate real flood signal near the water's edge.
// occurrence >= 50 instead requires water in at least half of all clear
// historical observations — a genuine "this is reliably wet" threshold,
// not "this was wet one time."
var permanentWaterRaw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').gte(50)
  .or(worldCoverForWaterMask.eq(80));
var permanentWater = permanentWaterRaw.focal_max({radius: 8, units: 'meters'});

var dem = ee.Image('USGS/SRTMGL1_003').clip(aoi);
var slope = ee.Terrain.slope(dem).rename('slope');

var floodCandidate = vhDrop.lt(vhDropThresholdDb)
  .and(permanentWater.not())
  .and(slope.lt(maximumSlopeDegrees));

var floodClosed = floodCandidate
  .selfMask().unmask(0)
  .focal_max({radius: closingRadiusMeters, units: 'meters'})
  .focal_min({radius: closingRadiusMeters, units: 'meters'});

var connectedPixels = floodClosed.selfMask().connectedPixelCount(100, true);

var floodBinary = floodClosed
  .updateMask(connectedPixels.gte(minimumConnectedPixels))
  .selfMask().unmask(0)
  .rename('flood').toByte().clip(aoi);


// ============================================================================
// 4. PREDICTOR STACK
// Now includes curvature and STI, matching the paper's predictor list more
// closely. flow_accum still excluded (r = 0.80 with TWI, found earlier).
// ============================================================================

var merit = ee.Image('MERIT/Hydro/v1_0_1');
var hand = merit.select('hnd').rename('hand').clip(aoi);
var flowAccum = merit.select('upa').clip(aoi); // used for TWI and STI, not kept as its own predictor

var slopeRad = slope.multiply(Math.PI / 180);
var twi = flowAccum.add(1).divide(slopeRad.tan().add(0.001)).log().rename('twi');

// Curvature: Laplacian of the DEM, a standard proxy for profile/plan
// curvature — positive values are convex (ridges), negative are concave
// (channels/depressions), same interpretation as the paper's curvature
// predictor (Section 2.2).
var curvature = dem.convolve(ee.Kernel.laplacian8(1, false)).rename('curvature').unmask(0);

// STI (Sediment Transport Index), Moore et al. (1991) formula, the same
// index the paper uses (Section 2.2):
// STI = (flow_accum / 22.13)^0.6 * (sin(slope) / 0.0896)^1.3
var sti = flowAccum.divide(22.13).pow(0.6)
  .multiply(slopeRad.sin().divide(0.0896).pow(1.3))
  .rename('sti')
  .unmask(0);

function maskS2Clouds(image) {
  var scl = image.select('SCL');
  var mask = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return image.updateMask(mask);
}

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate(preStart, preEnd)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(maskS2Clouds)
  .median();

var ndvi = s2.normalizedDifference(['B8', 'B4']).rename('ndvi').clip(aoi);

var worldCover = worldCoverForWaterMask.clip(aoi);

var roughness = worldCover.remap(
  [10, 20, 30, 40, 50, 60, 80, 90, 95, 100],
  [0.15, 0.07, 0.05, 0.035, 0.02, 0.03, 0.04, 0.06, 0.10, 0.05],
  0.05
).rename('roughness').clip(aoi);

var PREDICTORS = ['slope', 'hand', 'twi', 'curvature', 'sti', 'ndvi', 'roughness'];

var predictorStack = slope.addBands(hand).addBands(twi).addBands(curvature)
  .addBands(sti).addBands(ndvi).addBands(roughness);


// ============================================================================
// 5. DEPTH PROXY (for the regression model)
// No hydraulic model is available, so a physically-motivated proxy stands
// in for it: within the detected flood extent, a stronger drop in SAR
// backscatter (smoother, more open water) is treated as a rough proxy for
// deeper water. This is normalized 0–1, same convention as the paper's
// per-scenario min-max normalized depth (Section 2.4).
// ============================================================================

var depthProxyRaw = vhDrop.multiply(-1).updateMask(floodBinary); // flip sign so higher = "deeper"

var depthMinMax = depthProxyRaw.reduceRegion({
  reducer: ee.Reducer.minMax(),
  geometry: aoi,
  scale: 30,
  maxPixels: 1e13,
  tileScale: 4
});

var depthMin = ee.Number(depthMinMax.get('vh_drop_min'));
var depthMax = ee.Number(depthMinMax.get('vh_drop_max'));

var depthProxyNorm = depthProxyRaw.subtract(depthMin)
  .divide(depthMax.subtract(depthMin))
  .rename('depth_proxy');


// ============================================================================
// 6. SAMPLE POINTS, ASSIGN SPATIAL BLOCKS
// ============================================================================

// depth_proxy is deliberately NOT included here — it's only valid inside
// the flooded area, and bundling it with classification sampling caused
// every non-flooded point to get silently dropped by dropNulls (since
// depth_proxy is null everywhere flood=0), leaving only one class behind.
// It gets its own separate sampling step below (Section 6b).
var labeledImage = floodBinary.addBands(predictorStack);

var samples = labeledImage.stratifiedSample({
  numPoints: samplesPerClass,
  classBand: 'flood',
  region: aoi,
  scale: 30,
  seed: 42,
  geometries: true
});

samples = samples.map(function(feature) {
  var coords = feature.geometry().coordinates();
  return feature.set({lon: coords.get(0), lat: coords.get(1)});
});

// Spatially structured blocks along longitude, same principle as the
// paper's 10 contiguous blocks along the river's flow direction
// (Section 2.4, Figure 2). Faisalabad has no single dominant flow
// direction, so longitude is used as a reasonable default axis.
var lonStats = ee.Dictionary(samples.reduceColumns({reducer: ee.Reducer.minMax(), selectors: ['lon']}));
var lonMin = ee.Number(lonStats.get('min'));
var lonMax = ee.Number(lonStats.get('max'));
var blockWidth = lonMax.subtract(lonMin).divide(numFolds);

var samplesWithBlocks = samples.map(function(feature) {
  var lon = ee.Number(feature.get('lon'));
  var blockIdx = lon.subtract(lonMin).divide(blockWidth).floor().min(numFolds - 1).max(0);
  return feature.set('spatial_block', blockIdx);
});


// ============================================================================
// 6b. DEPTH SAMPLES — sampled separately, only from inside the flooded
// area, since depth_proxy has no meaning outside it. Kept independent of
// the classification samples above so dropNulls can't wipe out either one.
// ============================================================================

var depthLabeledImage = predictorStack.addBands(depthProxyNorm).updateMask(floodBinary);

var depthSamples = depthLabeledImage.sample({
  region: aoi,
  scale: 30,
  numPixels: samplesPerClass * 2,
  seed: 42,
  geometries: true,
  dropNulls: true,
  tileScale: 4
});

depthSamples = depthSamples.map(function(feature) {
  var coords = feature.geometry().coordinates();
  return feature.set({lon: coords.get(0), lat: coords.get(1)});
});

// Own block assignment, scoped to where the flooding actually is, rather
// than the full city's longitude range — otherwise most blocks would be
// empty, since flooding is concentrated rather than spread evenly.
var depthLonStats = ee.Dictionary(depthSamples.reduceColumns({reducer: ee.Reducer.minMax(), selectors: ['lon']}));
var depthLonMin = ee.Number(depthLonStats.get('min'));
var depthLonMax = ee.Number(depthLonStats.get('max'));
var depthBlockWidth = depthLonMax.subtract(depthLonMin).divide(numFolds);

var floodedSamples = depthSamples.map(function(feature) {
  var lon = ee.Number(feature.get('lon'));
  var blockIdx = lon.subtract(depthLonMin).divide(depthBlockWidth).floor().min(numFolds - 1).max(0);
  return feature.set('spatial_block', blockIdx);
});


// ============================================================================
// 7. SPATIAL K-FOLD CROSS-VALIDATION — CLASSIFICATION
// This replaces the single 80/20 split from the previous version. Every
// block is held out once, same logic as the paper's Table 2.
// ============================================================================

var foldIndices = ee.List.sequence(0, numFolds - 1);

var classificationFoldResults = foldIndices.map(function(foldNum) {
  foldNum = ee.Number(foldNum);
  var testFold = samplesWithBlocks.filter(ee.Filter.eq('spatial_block', foldNum));
  var trainFold = samplesWithBlocks.filter(ee.Filter.neq('spatial_block', foldNum));
  var testPositives = testFold.filter(ee.Filter.eq('flood', 1)).size();

  var classifier = ee.Classifier.smileRandomForest(numberOfTrees)
    .train({features: trainFold, classProperty: 'flood', inputProperties: PREDICTORS});

  var classified = testFold.classify(classifier);
  var cm = classified.errorMatrix('flood', 'classification');

  var precision = ee.Number(cm.consumersAccuracy().toList().flatten().get(1));
  var recall = ee.Number(cm.producersAccuracy().toList().flatten().get(1));
  var f1 = precision.multiply(recall).multiply(2)
    .divide(precision.add(recall).max(1e-9));

  return ee.Dictionary({
    fold: foldNum,
    precision: precision,
    recall: recall,
    f1: f1,
    test_positives: testPositives
  });
});

// Final classifier for the map: trained on ALL labeled samples.
var probabilityClassifier = ee.Classifier.smileRandomForest(numberOfTrees)
  .setOutputMode('PROBABILITY')
  .train({features: samples, classProperty: 'flood', inputProperties: PREDICTORS});

var riskImage = predictorStack.classify(probabilityClassifier).rename('flood_probability')
  .updateMask(permanentWater.not());

// Same-shape classifier (non-probability) for importance reporting.
var referenceClassifier = ee.Classifier.smileRandomForest(numberOfTrees)
  .train({features: samples, classProperty: 'flood', inputProperties: PREDICTORS});


// ============================================================================
// 8. SPATIAL K-FOLD CROSS-VALIDATION — DEPTH REGRESSION
// Only flooded samples carry a meaningful depth_proxy value, so the
// regression model trains on that subset. RMSE is reported per fold and
// averaged, matching the paper's Table 3 structure.
// ============================================================================

// floodedSamples was built in Section 6b, sampled independently and
// restricted to the flooded area, so it's ready to use directly here.

var regressionFoldResults = foldIndices.map(function(foldNum) {
  foldNum = ee.Number(foldNum);
  var testFold = floodedSamples.filter(ee.Filter.eq('spatial_block', foldNum));
  var trainFold = floodedSamples.filter(ee.Filter.neq('spatial_block', foldNum));

  var rmse = ee.Algorithms.If(
    testFold.size().gt(0),
    (function() {
      var regressor = ee.Classifier.smileRandomForest(numberOfTrees)
        .setOutputMode('REGRESSION')
        .train({features: trainFold, classProperty: 'depth_proxy', inputProperties: PREDICTORS});

      var predicted = testFold.classify(regressor, 'predicted_depth');
      var squaredErrors = predicted.map(function(feature) {
        var error = ee.Number(feature.get('predicted_depth')).subtract(feature.get('depth_proxy'));
        return feature.set('squared_error', error.pow(2));
      });
      return ee.Number(squaredErrors.aggregate_mean('squared_error')).sqrt();
    })(),
    -1 // sentinel value for "no flooded points in this block", filtered out client-side after evaluate
  );

  return ee.Dictionary({fold: foldNum, rmse: rmse});
});

// Final regressor for the map, trained on all flooded samples.
var finalRegressor = ee.Classifier.smileRandomForest(numberOfTrees)
  .setOutputMode('REGRESSION')
  .train({features: floodedSamples, classProperty: 'depth_proxy', inputProperties: PREDICTORS});

var depthImage = predictorStack.classify(finalRegressor, 'depth_proxy')
  .updateMask(riskImage.gt(0.5))
  .updateMask(permanentWater.not())
  .clamp(0, 1);


// ============================================================================
// 9. MAP PANEL — two switchable layers: risk (classification) and
// relative depth (regression)
// ============================================================================

var riskVis = {min: 0, max: 1, palette: ['ffffb2', 'fed976', 'feb24c', 'fd8d3c', 'f03b20', 'bd0026']};
var depthVis = {min: 0, max: 1, palette: ['deebf7', '9ecae1', '4292c6', '2171b5', '084594']};

var mapPanel = ui.Map();
mapPanel.setOptions('SATELLITE');
mapPanel.centerObject(aoi, 11);
mapPanel.setControlVisibility({all: false, zoomControl: true, mapTypeControl: true});

var riskLayer = ui.Map.Layer(riskImage, riskVis, 'Flood probability', true, 0.8);
var depthLayer = ui.Map.Layer(depthImage, depthVis, 'Relative depth proxy (flooded areas only)', false, 0.8);
mapPanel.layers().add(riskLayer);
mapPanel.layers().add(depthLayer);
mapPanel.layers().add(ui.Map.Layer(floodBinary.selfMask(), {palette: ['ff5500']}, 'Detected 2025 event extent', false));
mapPanel.layers().add(ui.Map.Layer(permanentWater.selfMask(), {palette: ['0d47a1']}, 'River / permanent water (excluded from risk)', true));

var boundaryOutline = ee.Image().byte().paint({featureCollection: faisalabad, color: 1, width: 3});
mapPanel.layers().add(ui.Map.Layer(boundaryOutline, {palette: ['ffffff']}, 'Faisalabad boundary', true));


// ============================================================================
// 10. LAYER TOGGLE, OPACITY, CLICK-TO-INSPECT
// ============================================================================

var layerSelect = ui.Select({
  items: ['Flood probability', 'Relative depth proxy'],
  value: 'Flood probability',
  onChange: function(value) {
    riskLayer.setShown(value === 'Flood probability');
    depthLayer.setShown(value === 'Relative depth proxy');
  },
  style: {width: '180px'}
});

var opacitySlider = ui.Slider({min: 0, max: 1, value: 0.8, step: 0.05, style: {width: '160px'}});
opacitySlider.onChange(function(value) {
  riskLayer.setOpacity(value);
  depthLayer.setOpacity(value);
});

mapPanel.add(ui.Panel({
  widgets: [
    ui.Label('Layer', {fontSize: '11px'}), layerSelect,
    ui.Label('Opacity', {fontSize: '11px', margin: '8px 0 0 0'}), opacitySlider
  ],
  style: {position: 'top-right', padding: '8px'}
}));

var legendPanel = ui.Panel({style: {position: 'bottom-left', padding: '8px'}});
var legendTitle = ui.Label('Flood probability', {fontWeight: 'bold', fontSize: '12px'});
var legendGradient = ui.Thumbnail({
  image: ee.Image.pixelLonLat().select('longitude'),
  params: {bbox: [0, 0, 1, 0.1], dimensions: '200x12', format: 'png', min: 0, max: 1, palette: riskVis.palette},
  style: {stretch: 'horizontal', margin: '4px 0'}
});
legendPanel.add(legendTitle);
legendPanel.add(legendGradient);
legendPanel.add(ui.Panel({
  widgets: [
    ui.Label('Low', {margin: '0px 0px 0px 4px', fontSize: '10px'}),
    ui.Label('High', {margin: '0px 0px 0px 150px', fontSize: '10px'})
  ],
  layout: ui.Panel.Layout.flow('horizontal')
}));
mapPanel.add(legendPanel);

layerSelect.onChange(function(value) {
  riskLayer.setShown(value === 'Flood probability');
  depthLayer.setShown(value === 'Relative depth proxy');
  legendTitle.setValue(value);
  legendGradient.setParams({
    bbox: [0, 0, 1, 0.1], dimensions: '200x12', format: 'png', min: 0, max: 1,
    palette: value === 'Flood probability' ? riskVis.palette : depthVis.palette
  });
});

var inspectLabel = ui.Label('Click the map to check values at a point', {fontSize: '12px'});
mapPanel.add(ui.Panel({widgets: [inspectLabel], style: {position: 'top-left', padding: '8px', width: '250px'}}));

mapPanel.onClick(function(coords) {
  inspectLabel.setValue('Loading...');
  var point = ee.Geometry.Point([coords.lon, coords.lat]);
  var values = riskImage.addBands(depthImage).reduceRegion({reducer: ee.Reducer.first(), geometry: point, scale: 30});
  values.evaluate(function(result) {
    var risk = result.flood_probability;
    var depth = result.depth_proxy;
    var text = coords.lat.toFixed(4) + ', ' + coords.lon.toFixed(4) + '\n';
    text += risk !== null && risk !== undefined ? 'Risk: ' + Math.round(risk * 100) + '%' : 'Risk: no data';
    text += '  |  ';
    text += depth !== null && depth !== undefined ? 'Relative depth: ' + Math.round(depth * 100) + '%' : 'Depth: not flooded / no data';
    inspectLabel.setValue(text);
  });
});


// ============================================================================
// 11. SIDE PANEL
// ============================================================================

var sidePanel = ui.Panel({style: {width: '340px', padding: '16px'}, layout: ui.Panel.Layout.flow('vertical')});

sidePanel.add(ui.Label('Faisalabad Flood Risk & Depth', {fontWeight: 'bold', fontSize: '18px', margin: '0 0 4px 0'}));
sidePanel.add(ui.Label('Classification + regression, Random Forest, ' + numFolds + '-fold spatial cross-validation', {fontSize: '11px', color: '666666', margin: '0 0 16px 0'}));

sidePanel.add(ui.Label('CLASSIFICATION PERFORMANCE (extent)', {fontWeight: 'bold', fontSize: '11px', color: '888888', margin: '0 0 6px 0'}));
var classPerfLoading = ui.Label('Running ' + numFolds + '-fold cross-validation...', {fontSize: '12px', color: '999999'});
sidePanel.add(classPerfLoading);

sidePanel.add(ui.Label('REGRESSION PERFORMANCE (relative depth)', {fontWeight: 'bold', fontSize: '11px', color: '888888', margin: '16px 0 6px 0'}));
var regressionPerfLoading = ui.Label('Running ' + numFolds + '-fold cross-validation...', {fontSize: '12px', color: '999999'});
sidePanel.add(regressionPerfLoading);

sidePanel.add(ui.Label('PREDICTOR IMPORTANCE', {fontWeight: 'bold', fontSize: '11px', color: '888888', margin: '16px 0 6px 0'}));
var importanceLoading = ui.Label('Computing...', {fontSize: '12px', color: '999999'});
sidePanel.add(importanceLoading);

function metricRow(label, value) {
  return ui.Panel({
    widgets: [
      ui.Label(label, {fontSize: '12px', margin: '2px 0'}),
      ui.Label(value, {fontSize: '12px', fontWeight: 'bold', margin: '2px 0', textAlign: 'right'})
    ],
    layout: ui.Panel.Layout.flow('horizontal'),
    style: {stretch: 'horizontal'}
  });
}

function foldTable(rows, columns) {
  var header = ui.Panel({
    widgets: columns.map(function(c) { return ui.Label(c, {fontSize: '10px', fontWeight: 'bold', color: '888888'}); }),
    layout: ui.Panel.Layout.flow('horizontal'), style: {stretch: 'horizontal'}
  });
  var table = ui.Panel({widgets: [header]});
  rows.forEach(function(row) {
    table.add(ui.Panel({
      widgets: row.map(function(v) { return ui.Label(String(v), {fontSize: '10.5px'}); }),
      layout: ui.Panel.Layout.flow('horizontal'), style: {stretch: 'horizontal'}
    }));
  });
  return table;
}

// Fill in classification results once all folds finish.
classificationFoldResults.evaluate(function(folds, error) {
  if (error || !folds) {
    classPerfLoading.setValue('Error: ' + (error || 'no result returned'));
    return;
  }
  classPerfLoading.setValue('');

  var validFolds = folds.filter(function(f) { return f.test_positives > 0; });
  var skippedCount = folds.length - validFolds.length;

  var f1s = validFolds.map(function(f) { return f.f1; });
  var mean = f1s.reduce(function(a, b) { return a + b; }, 0) / f1s.length;
  var variance = f1s.reduce(function(a, b) { return a + Math.pow(b - mean, 2); }, 0) / f1s.length;
  var std = Math.sqrt(variance);

  var rows = folds.map(function(f) {
    if (f.test_positives === 0) {
      return [f.fold, '—', '—', 'no flood pts'];
    }
    return [f.fold, f.precision.toFixed(3), f.recall.toFixed(3), f.f1.toFixed(3)];
  });

  var widgetsList = [
    metricRow('Mean F1-score', mean.toFixed(3) + ' ± ' + std.toFixed(3)),
    foldTable(rows, ['Fold', 'Prec.', 'Recall', 'F1'])
  ];
  if (skippedCount > 0) {
    widgetsList.push(ui.Label(
      skippedCount + ' fold(s) excluded from the mean — their test block had no flooded points (flooding is concentrated, not evenly spread across the city).',
      {fontSize: '10px', color: '999999', margin: '4px 0 0 0'}
    ));
  }

  var panel = ui.Panel(widgetsList);
  sidePanel.widgets().set(3, panel);
});

// Fill in regression results once all folds finish.
regressionFoldResults.evaluate(function(folds, error) {
  if (error || !folds) {
    regressionPerfLoading.setValue('Error: ' + (error || 'no result returned'));
    return;
  }
  regressionPerfLoading.setValue('');
  var validFolds = folds.filter(function(f) { return f.rmse !== null && !isNaN(f.rmse) && f.rmse >= 0; });
  var rmses = validFolds.map(function(f) { return f.rmse; });
  var mean = rmses.reduce(function(a, b) { return a + b; }, 0) / rmses.length;
  var variance = rmses.reduce(function(a, b) { return a + Math.pow(b - mean, 2); }, 0) / rmses.length;
  var std = Math.sqrt(variance);

  var rows = validFolds.map(function(f) {
    return [f.fold, (f.rmse * 100).toFixed(1) + '%'];
  });

  var panel = ui.Panel([
    metricRow('Mean RMSE', (mean * 100).toFixed(1) + '% ± ' + (std * 100).toFixed(1) + '%'),
    ui.Label('(relative units, 0-1 scale — not meters)', {fontSize: '10px', color: '999999', margin: '0 0 4px 0'}),
    foldTable(rows, ['Fold', 'RMSE'])
  ]);
  sidePanel.widgets().set(5, panel);
});

// Fill in predictor importance.
ee.Dictionary(referenceClassifier.explain()).get('importance').evaluate(function(importance, error) {
  if (error || !importance) {
    importanceLoading.setValue('Error: ' + (error || 'no result returned'));
    return;
  }
  importanceLoading.setValue('');
  var total = 0;
  PREDICTORS.forEach(function(p) { total += importance[p] || 0; });

  var sorted = PREDICTORS
    .map(function(p) { return {name: p, value: (importance[p] || 0) / total * 100}; })
    .sort(function(a, b) { return b.value - a.value; });

  var barsPanel = ui.Panel();
  sorted.forEach(function(item) {
    var barWidth = Math.round(item.value * 2) + 'px';
    barsPanel.add(ui.Label(item.name + '  —  ' + item.value.toFixed(1) + '%', {fontSize: '11px', margin: '6px 0 2px 0'}));
    barsPanel.add(ui.Panel({
      widgets: [ui.Panel({style: {backgroundColor: 'e0a458', width: barWidth, height: '6px'}})],
      style: {backgroundColor: 'eeeeee', width: '200px', height: '6px', margin: '0 0 4px 0'}
    }));
  });
  sidePanel.widgets().set(7, barsPanel);
});


// ============================================================================
// 12. ASSEMBLE THE APP
// ============================================================================

ui.root.clear();
ui.root.add(ui.SplitPanel({
  firstPanel: mapPanel,
  secondPanel: sidePanel,
  orientation: 'horizontal',
  wipe: false,
  style: {stretch: 'both'}
}));
