# Phase 1 — Feasibility and architecture

Status: these decisions were implemented. Scores are in `docs/experimental_results.md` after `python main.py`. Satellite scenes are still absent until Earth Engine is authenticated.

Numbers in this note were computed from the local CAMELS-IND files on 28 November 2026. They are not literature estimates.

## 1. What is on disk

Root: `data/CAMELS_IND_All_Catchments/` (version 2.2, March 2025 changelog).

| Component | Present | Contents |
| --- | --- | --- |
| Attributes | Yes | 8 CSV files, 472 catchments, 15 river basins |
| Forcings | Yes | 472 daily files, 1 Jan 1980 – 31 Dec 2020, 14,976 days, no duplicate dates |
| Observed discharge | Yes | `streamflow_timeseries/streamflow_observed.csv`, same dates, one column per gauge |
| Published LSTM discharge | Yes | `lstm_pred_streamflow.csv`, complete, external benchmark only |
| Geometries | Yes | Catchment polygons and gauge points, EPSG:4326. Basin outline has no useful attributes |
| River centerlines | No | Not in this bundle |
| Satellite imagery | No | Must be acquired later through Google Earth Engine |
| Water level | No | Not in this bundle, although India-WRIS has it upstream of CAMELS-IND |

Gauge identifiers are inconsistent across files (`7007`, `07007`, `3001`, `03001`). The twin will use one canonical form: a zero-padded 5-character string (`07007`).

Observed and published-LSTM discharge are in m³/s (CAMELS-IND Table A1). Hydrological signature fields such as `q_mean` are in mm/day. A unit check on 228 gauges with a published `q_mean` gave a median ratio of 1.00 between `Q(m³/s) * 86.4 / ghi_area(km²)` and `q_mean`. The raw time series will stay in m³/s.

Forcing columns that are actually populated for gauge 07007:

- Complete: precipitation (IMD, mm/day), temperature, radiation, wind, relative humidity, canopy and surface evaporation, four IMDAA soil-moisture layers, `pet_gleam`, `aet_gleam`.
- Incomplete: `pet(mm/day)` is missing for all 366 days of 1980 and present afterwards (Singer et al. PET starts in 1981). The twin will not use this column. `pet_gleam` is the PET variable.

There are no negative discharges in the observed file.

## 2. Binding data constraints

These constraints decide the architecture. Later phases must not design around data that is not here.

1. Discharge and forcings end on 31 Dec 2020. For Gomlai, observed discharge is complete from 1 Jan 1980 through 31 Jan 2019 (700 missing days, all of them Feb 2019–Dec 2020). There is no 2020 discharge to validate against.
2. Sentinel-1A routine IW data begin in early October 2014. Sentinel-2 begins in 2015 and is not required.
3. The only period in which daily discharge and Sentinel-1 can both exist for Gomlai is 1 Oct 2014 – 31 Dec 2018 (1,553 days). January 2019 has discharge but is too short to treat as a satellite validation year. 2019–2020 cannot be used for prediction-versus-observation tests at this gauge.
4. Sentinel-1 revisits are on the order of 6–12 days, not daily. The hydrological clock and the satellite clock are different. The twin must store both timestamps and must mark the satellite state stale between scenes.
5. Forcings and discharge are catchment-lumped. Satellite water is pixel-based. The legal integration is: classify water on pixels inside the catchment polygon, then aggregate to a catchment water fraction and inundated area. Gauge discharge will never be painted onto pixels.
6. This bundle has no pixel flood labels. Intersection-over-Union against a flood map will be reported only if an independent reference map is obtained for a specific event. It will not be invented.
7. `lstm_pred_streamflow.csv` is the published regional LSTM of Mangukiya et al. It is not an observation, not a training target, and not a gap filler. It may be scored later as an external benchmark on the same test days.
8. There is no live CWC or India-WRIS feed in this project. The operational cycle is a strict historical replay. A later live adapter can reuse the same state interface. The project will not claim real-time synchronization.

Across all 472 gauges, 2019 has no gauge with at least 90% of days present, and 2020 is almost empty (82.8% of gauges have no 2020 discharge at all). The 2019–2020 gap is a dataset limit, not a Gomlai accident.

## 3. Catchment decision

Primary catchment: **Gomlai, gauge `07007`**, Brahmani River, Brahmani–Baitarani basin.

| Property | Value |
| --- | --- |
| GHI station | `brba_gomla` |
| Gauge | 21.83544 N, 84.94374 E |
| Area | 21,758 km² (GHI), 21,950 km² (CWC) |
| Elevation | mean 503 m, min 133 m, max 1,110 m, gauge 147 m |
| Mean slope | 7.66° |
| Annual precipitation | 1,329 mm |
| Mean discharge | 344 m³/s (1.385 mm/day) |
| Monsoon vs winter mean flow | 9,119 vs 271 m³/s |
| Baseflow index | 0.46 |
| Land cover | trees 40%, crops 40%, built 4%, open water 0.9% |
| Dams recorded in attributes | 3; reservoir index 0.13; flood-control fraction 0 |
| Discharge completeness before 1 Oct 2014 | 100% |
| Discharge completeness 1 Oct 2014 – 31 Dec 2018 | 100%, including every JJAS day |
| Observed range | 1.11 – 12,999.93 m³/s |

Why this gauge:

- The pre-satellite record is complete, so a forecast model can be trained without touching the Sentinel years.
- The joint hydro-satellite window is complete. Several neighbouring flood gauges are not.
- Area is large enough for a catchment water fraction to be meaningful and still one polygon. The Mahanadi outlet at Tikarpara is 126,896 km² and is a poor first twin for interactive satellite processing.
- The monsoon regime is strong, so a flood-condition threshold is hydrologically real.

Honest limits of this choice:

- Minimum elevation is 133 m. Gomlai is a middle-Brahmani gauge, not the coastal delta. Sentinel-1 here can see valley and floodplain inundation inside this polygon. It cannot represent the Brahmani delta downstream.
- Jenapur (`07009`, 36,131 km², minimum elevation 9 m) is the delta gauge and is also nearly complete through 2018, but it is larger, more regulated (reservoir index 0.42, 17 dams), and is deferred.
- Anandpur on the Baitarani (`07002`, 8,655 km²) is the smaller floodplain alternative and is also deferred.
- Open-water fraction in the static land-cover attribute is under 1%. Detectable flood signal will be episodic inundation above a permanent-water mask, not a large standing-water area.

### July 2017 peak, to be tested rather than assumed

On 27 July 2017 the gauge reads 12,999.93 m³/s, and 12,872.99 m³/s the next day, after catchment-mean rain of 55, 65, 36 and 62 mm on 23–26 July. The peak day itself has 30 mm. The rise from 4,552 m³/s on 26 July to 12,999 m³/s on 27 July, then the fall to 3,978 m³/s on 29 July, is very sharp for a 21,758 km² catchment. The replay will keep the value, flag it, and report peak metrics with and without that single day. It will not be hardcoded as a flood label.

Other annual maxima in the satellite window occur after the rain has already fallen (for example 4 Aug 2015: 6,433 m³/s on a 3 mm day). The forecast must use lagged rainfall and antecedent wetness, not same-day rain alone.

## 4. What the twin represents

The physical system is the Gomlai catchment upstream of the CWC gauge.

| Quantity | Role in the twin | Source |
| --- | --- | --- |
| Precipitation, PET, actual ET, temperature, humidity, wind, radiation | Observed catchment forcings | CAMELS-IND daily means |
| Soil moisture, four layers | Observed catchment wetness | IMDAA via CAMELS-IND |
| Discharge | Observed outlet state | India-WRIS via CAMELS-IND |
| Elevation, slope, area, land cover, soils, dams | Static physical description | CAMELS-IND attributes |
| Catchment polygon, gauge point | Geometry | Local shapefile, EPSG:4326 |
| Inundated fraction and area | Derived satellite state | Sentinel-1, aggregated inside the polygon |
| Terrain slope mask, permanent water | Auxiliary masks for the satellite branch | Copernicus DEM GLO-30 and JRC Global Surface Water, via Earth Engine |
| Future discharge | Prediction, then a separately stored corrected prediction | Forecasting model and bias corrector |
| High-flow condition | Derived indicator | Discharge compared with a threshold frozen from the training period |

Directly observed, derived, predicted, and corrected values are different record types. A field that does not carry one of those labels is a defect.

## 5. System architecture

One process owns the cycle. Modules do not call each other in a hidden order.

```
physical catchment (Gomlai polygon + static attributes)
        |
        v
acquisition (CAMELS files; Sentinel-1 when Earth Engine is authenticated)
        |
        v
preprocessing (quality flags, canonical ids, feature lags, scene aggregation)
        |
        v
state store (SQLite)  <-- only legal memory of the twin
        |
        v
forecast at T for T+h, written before the observation at T+h is read
        |
        v
replay clock advances; observation at T+h is admitted
        |
        v
residual = observed - stored prediction
        |
        +--> state update: observed discharge replaces the current observed state
        |
        +--> forecast correction: seasonal bias state is updated and applied to the next raw forecast
        |
        v
history remains queryable; the next forecast is issued
```

### 5.1 Acquisition

- `acquisition/camels_loader.py` reads attributes, the Gomlai forcing file, the Gomlai discharge column, and the catchment polygon. It does not load all 472 catchments into the twin.
- `acquisition/gee_sentinel.py` is a separate branch. It searches `COPERNICUS/S1_GRD` over the polygon from 1 Oct 2014 through 31 Dec 2018, IW mode, VV and VH. Processing stays on the Earth Engine servers: speckle reduction, slope mask, permanent-water mask, and catchment aggregation. The local result is a small scene table plus a few event rasters, not a 10 m archive of the whole basin.
- Earth Engine is not installed in the current environment and requires an authenticated Google project. The hydro twin, replay, feedback loop, and tests must run with the satellite branch disabled. When scenes have been exported once, replay reads the cached scene table so results do not depend on a live GEE call.
- Every acquired row stores source, variable, time, spatial support (`catchment` or `scene`), and the file or image id it came from.

### 5.2 Processing and clocks

- Hydrological features for a forecast issued at the end of day T may use observations dated on or before T. They may use lagged discharge through T, because the gauge value for today is known when tomorrow is forecast.
- They may not use discharge, rainfall, soil moisture, or a satellite scene dated after T.
- A satellite scene updates only the satellite component, and only on its acquisition time. Days without a scene keep the previous satellite value and an `age_days` field. Age is visible in the state. It is not filled by interpolation in version 1.
- Duplicate writes of the same source, variable, and timestamp are rejected.

### 5.3 State store

SQLite, one file, created by the application. PostgreSQL is unnecessary for one catchment.

Tables:

- `observations` — forcings and discharge actually admitted by the replay clock
- `satellite_scenes` — scene time, orbit direction, VV/VH summaries, water fraction, inundated area, mask settings, image id
- `digital_states` — one row per state update, with a `kind` of `observed`, `derived`, `predicted`, or `corrected`
- `predictions` — issued time, target time, horizon, raw value, model version, feature timestamp (the latest input time used)
- `residuals` — prediction id, observation id, error, absolute error, percent error
- `corrections` — bias state before and after, correction applied, whether an observation was present
- `model_versions` — algorithm, train window, parameters, validation scores
- `replay_log` — each clock step and any skipped day

The current state is the latest row of each kind. History is the table, not a separate copy.

### 5.4 Forecast model

The predictive engine is one component of the twin, not the twin.

Selected model: **LightGBM gradient-boosted trees**, trained on one catchment, target `Q(t+1)` in a log1p transform, metrics reported after inverse transform in m³/s.

Why this model:

- About 30 years of complete daily data exist before the test window. That is enough for lagged rainfall-runoff features and not a good reason to start with a deep sequence model.
- Trees handle the monsoon threshold behaviour and the mixed units of the forcings without a hand-built rainfall-runoff structure.
- Retraining and ablation stay cheap, which matters because the feedback design has to be compared against a frozen model.
- Random Forest is the weaker tree baseline (less suitable for this sample size and for sharp peaks) and will be reported only as a comparison if it is cheap to run.
- An LSTM is a reasonable alternative for multi-day memory, and the CAMELS-IND paper already provides a regional LSTM benchmark. Training another LSTM does not create the twin, and the published predictions must not leak into training. LSTM is deferred unless the tree model and the persistence baseline fail in a way that more memory would plausibly fix.

Features, all known at the end of day T:

- Precipitation lags and rolling sums (1, 2, 3, 7, 15, 30 days)
- `pet_gleam`, `aet_gleam`, four soil-moisture layers, temperature
- Observed discharge lags 1, 2 and 3 days (that is, Q(T), Q(T-1), Q(T-2) when predicting Q(T+1))
- Day of year, represented as sine and cosine

Satellite features are not inputs to this discharge model. Most of the training record has no Sentinel-1 scene, and a sparse inundation fraction would either be imputed dishonestly or would dominate a few flood days. Inundation is its own state.

Chronological split, fixed before any test score is computed:

| Split | Dates | Role |
| --- | --- | --- |
| Train | 1 Jan 1980 – 31 Dec 2009 | Fit the model |
| Validation | 1 Jan 2010 – 31 Dec 2013 | Choose tree depth, learning rate, and the bias-correction half-life |
| Replay / test | 1 Jan 2014 – 31 Dec 2018 | Untouched until the model and the corrector are frozen |

The first nine months of 2014 have discharge and no Sentinel-1. They still belong to the test replay. Satellite state begins when the first scene exists.

Horizons: 1 day is the primary target, because that is the step of the feedback loop. A 3-day horizon is stored as a second prediction stream and is not used to tune the 1-day corrector.

Metrics, on the replay window only, raw and corrected separately:

- NSE, KGE, RMSE, MAE on m³/s
- The same four metrics on days above the training-period Q95
- Peak error on the annual maximum of each test year, with 27 July 2017 also reported excluded
- Persistence baseline: predict Q(T+1) = Q(T)
- Optional external benchmark: published CAMELS-IND LSTM, same days, labeled as external

A high-flow day is `Q` at or above the 95th percentile of training discharge. That threshold is computed from 1980–2009 only.

### 5.5 Feedback: two different operations

**State update.** When the replay admits the discharge for day T+h, the current observed discharge state becomes that value. This happens whether or not a prediction exists. It does not change model weights.

**Forecast correction.** The raw model stays frozen during a replay step. A separate bias state is updated from the residual of predictions whose target day has now been observed.

Chosen corrector: **seasonal additive bias in log1p space**, updated by an exponential moving average.

- Two bias states: June–September, and the rest of the year. A single rolling mean mixes near-zero dry-season residuals with monsoon residuals and will overcorrect one of them.
- Half-life is selected on 2010–2013 validation KGE. It is not tuned on 2014–2018.
- The applied shift is capped at a magnitude also chosen on the validation window, so one extreme residual cannot dominate the next forecast.
- If the observation is missing, the bias state is left unchanged and the prediction is marked uncorrected for that cycle.
- Correction quality is the difference in test NSE, KGE, and peak error between raw and corrected forecasts. Improvement on training days does not count.

**Recalibration.** The model is not refit after every day. The replay will additionally run one scheduled experiment: refit at the end of each test year using only data up to that date, and compare that refit with the frozen model plus bias correction. The scheduled refit is adopted only if validation-style performance on the preceding year improves. Until that comparison exists, the operating twin is frozen model plus bias correction plus observation update.

### 5.6 Satellite branch

Used for the inundation component of the state, not for the discharge model.

- Collection: Sentinel-1 GRD, IW, VV and VH, both orbit directions stored separately because backscatter levels differ.
- Speckle: focal median on the server before thresholding.
- Terrain: Copernicus DEM GLO-30 slope mask so steep slopes are not called water.
- Permanent water: JRC Global Surface Water occurrence, so the flood fraction is water above the permanent mask.
- Detection: drop in VV relative to a dry-season reference composite built only from scenes before the scene being classified. The reference cannot include later floods.
- Stored outputs: scene id, time, orbit, catchment water fraction, inundated km², and, for the July 2017 spell only, a coarse raster for the dashboard.
- Sentinel-2 is not part of version 1. Monsoon cloud cover makes it a weak primary flood sensor, and it does not exist for 2014.

Pixel IoU is out of scope until a reference flood map is actually in the repository. The satellite evaluation in version 1 is the scene table itself: acquisition count, revisit gaps, and the water-fraction series beside discharge. Any claim that water fraction “detects floods” has to be earned by that comparison, not asserted.

### 5.7 Replay

`digital_twin/historical_replay.py` is the only procedure that advances time.

For each day D from 1 Jan 2014 through 31 Dec 2018:

1. Assert that no observation with date > D−1 has been written.
2. Issue the forecast for D using the model and the bias state as they exist at the end of D−1. Store it.
3. Admit forcings and discharge for D.
4. Admit any satellite scene whose acquisition time falls on D.
5. Match the stored forecast to the discharge observation. Write the residual.
6. Update the observed state.
7. Update the bias state.
8. Write the replay log row.

A test will fail the build if a forecast row’s feature timestamp is after its issue time, or if a residual is computed against a future observation.

### 5.8 Dashboard

Streamlit is already installed. The dashboard reads SQLite and cached GeoJSON or rasters. It does not recompute the twin and it does not contain literal demonstration series.

Pages:

1. Map — catchment polygon, gauge, DEM hillshade once exported. No invented river line. A river centerline is added only if a traceable public layer is later stored in the repo.
2. Satellite — scene dates, water fraction, and the July 2017 raster if the GEE export has been run. Empty state if it has not.
3. Hydrology — rainfall, observed discharge, raw prediction, corrected prediction.
4. State — latest observed, derived, predicted, and corrected values, with their timestamps and satellite age.
5. Feedback — residual series, the two seasonal bias states, raw versus corrected metrics.
6. System — last replay day, last scene date, model version, rows rejected as duplicates, days skipped for missing discharge.

### 5.9 Code layout

The layout in the project brief is the layout to use. Files that version 1 does not need will not be created empty. In particular there is no Sentinel-2 module and no PostgreSQL module.

Configuration lives in `config/settings.py`: canonical gauge id, paths, split dates, horizon, and the training-period high-flow rule. Tests cover chronology, state labels, missing-observation behaviour, and one full replay step on a short fixture cut from the real Gomlai series.

## 6. Relation to existing systems

| System | What it already does | What this project does not copy |
| --- | --- | --- |
| CAMELS-IND regional LSTM | Batch discharge hindcast for 472 catchments | No per-catchment state, no satellite clock, no stored forecast that is later scored against a newly admitted observation |
| GloFAS | Operational global ensemble flood forecast | Not a local inspectable state ledger, and not this catchment’s gauge archive |
| Google Flood Hub | Operational inundation forecasts | Proprietary; not a research twin of one CAMELS gauge |
| Copernicus EMS | On-demand Sentinel-1 flood delineation | Event maps, not a hydrological state that is updated and corrected through time |

The defensible contribution is the implemented cycle for one well-specified Indian gauge: separate hydrological and satellite clocks, predictions stored before the matching observation is read, and state update separated from forecast-bias correction. It is not a new SAR algorithm and it is not a claim to beat the published regional LSTM.

## 7. What is not being claimed

- Continuous or real-time synchronization with the Brahmani.
- Pixel-level discharge, depth, or velocity.
- A calibrated hydraulic flood extent.
- Skill on 2019–2020 discharge.
- That the 27 July 2017 peak is hydraulically verified.
- That high NSE by itself means the twin works. The system tests are the replay log, the chronology checks, and the raw-versus-corrected comparison on 2014–2018.

## 8. Phase 2, when implementation starts

Phase 2 only loads and checks data. It does not train a model.

- Canonical loader for gauge `07007`.
- Written verification: 14,976 forcing days, 700 missing discharge days confined to 2019-02-01 through 2020-12-31, polygon id `07007`, CRS EPSG:4326.
- A machine-readable data dictionary of the columns the twin will use, including units.
- No Earth Engine calls until the hydro path is verified.
