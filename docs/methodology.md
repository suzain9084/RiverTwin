# Methodology

This note matches the code in the repository. `docs/experimental_results.md` is produced by `python main.py` and is the only place where performance numbers are claimed.

## Physical system

The twin represents the Gomlai catchment, CAMELS-IND gauge `07007`, on the Brahmani River. The outlet state is observed discharge in m³/s. Catchment-mean forcings are precipitation, temperature, GLEAM potential and actual evapotranspiration, and four IMDAA soil-moisture layers. Static attributes and the EPSG:4326 polygon describe the basin. They are not time-varying model inputs, because a single-catchment model cannot learn from a constant.

The Singer `pet` column is empty for all of 1980, so it is not used. `pet_gleam` is complete and is the potential-evapotranspiration input.

The published file `lstm_pred_streamflow.csv` is not an observation, not a training target, and not a feature.

## Clocks

The hydrological series is daily. A forecast issued at the end of day T uses observations dated on or before T and predicts discharge on T+1. The three-day forecast uses the same rule with a three-day lead and does not update the bias state.

Sentinel-1, when a scene table is present, updates a separate water-fraction state on the scene date. Days between scenes keep the last fraction and store its age. The fraction is not interpolated. Gauge discharge is not written onto pixels.

There is no scene table until Google Earth Engine is authenticated and `python main.py --gee` is run, or until a real export is placed at `data/satellite/gomlai_s1_scenes.csv`. The hydrological replay runs either way.

## Forecast

The one-day model is LightGBM trained on `log1p(discharge)`. Predictions are transformed back with `expm1` and clipped at zero. Features are lagged rainfall, rolling rainfall sums, an antecedent precipitation index with decay 0.9, lagged PET, actual ET, soil moisture, temperature, and the three most recent observed discharges, plus the sine and cosine of the target day of the year. The day-of-year terms are calendar information. They are not observations.

Four configurations are scored on 2010–2013 by KGE. The winner is frozen. The three-day model is trained on 1980–2009 with those same hyperparameters. It is not re-tuned.

Sample weights, where a configuration uses them, are `1 + Q / median(Q)` on the training rows of that fit. The rule is fixed. It is not fit on the replay years.

## Splits

| Role | Dates |
| --- | --- |
| Train | 1 Jan 1980 – 31 Dec 2009 |
| Validation | 1 Jan 2010 – 31 Dec 2013 |
| Replay test | 1 Jan 2014 – 31 Dec 2018 |

Discharges from February 2019 through December 2020 are missing at this gauge. Those days are not scored.

The high-flow threshold is the 95th percentile of observed discharge in the training window. Test discharges do not enter that calculation.

## Feedback

Two operations are separate.

State update: when the replay admits a discharge, that value becomes the observed state. Model weights do not change.

Forecast correction: two exponential moving averages of the raw model's `log1p` error, one for June–September and one for the other months. The half-life and the cap are chosen by validation KGE. If the best validation gain is smaller than 0.005 KGE, the cap is set to 0 and the corrected forecast equals the raw forecast. The residual used to update the bias is always observed minus raw, in log1p space. A missing observation leaves the bias where it is.

The bias state starts at zero on 1 Jan 2010, walks through the validation cycle, and continues into 2014–2018. That carries information that would have been known at the end of 2013. It does not use 2014–2018 observations until each of those days is admitted.

Retraining is a reported experiment only. At the end of each year from 2014 through 2017, a new model is fit on all complete days from 1980 through that year and scored on the next year. The stored replay remains the frozen model.

## Satellite water fraction

When Earth Engine is available, each Sentinel-1 IW GRD scene with VV and VH is reduced inside the catchment polygon:

- 50 m focal median
- slope mask from Copernicus DEM GLO-30, slope below 15 degrees
- permanent water from JRC Global Surface Water occurrence of at least 50 percent
- flood pixel: VV at least 3 dB below a dry-season reference median built only from earlier scenes
- water fraction: mean of the flood mask on valid pixels
- inundated area: water fraction times valid fraction times polygon area

The 3 dB and 15 degree values are fixed in code before any scene is classified. They are not adjusted to the July 2017 peak. Pixel intersection-over-union is not reported, because this dataset has no flood-extent labels.

## Replay record

SQLite stores history for 1980–2009 in bulk, then the validation and replay cycles day by day. A prediction row is inserted at issue time. The observation for that target day is inserted when the day is admitted. The tests check that the prediction's record number is smaller than the observation's.

## Scores

NSE, KGE, RMSE, MAE, and Pearson R² are reported for persistence, the raw model, and the corrected model. The same scores are reported on high-flow days and on rising limbs. Annual peaks are listed, including a flag for a one-day spike. The flag uses the neighbouring days and is an evaluation label only. It is not a model input, and the flagged day remains in the main scores.

## What is out of scope

Live India-WRIS updates, pixel discharge or depth, a hydraulic flood map, Sentinel-2, and a claim that this replay is a real-time digital twin.
