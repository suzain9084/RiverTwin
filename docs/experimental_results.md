# Experimental results

These numbers were written by `python main.py` from `outputs/evaluation.json`.
They are the Gomlai replay, gauge 07007. They are not literature values.

## Design

- Gauge: Gomlai (`07007`), Brahmani, area 21758 km².
- Model: lgbm-07007-h1-1980-2009, parameters `{'name': 'leaves63', 'num_leaves': 63, 'learning_rate': 0.05, 'n_estimators': 400, 'min_child_samples': 40, 'weighted': False}`.
- Train 1980–2009, validation 2010–2013, replay 2014–2018.
- High-flow threshold, frozen from the training discharge: 1639.0 m³/s.
- Bias corrector: half-life 14 days, cap 0.0.
- Bias decision: no_correction. No bias setting improved validation KGE by the pre-set margin, so the cap is 0 and the corrected forecast equals the raw forecast.
- Satellite: not_requested; scene table no_scenes.

## One-day discharge on 2014–2018

| Series | n | RMSE | MAE | NSE | KGE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence | 1826 | 439.298 | 101.641 | 0.699 | 0.849 | 0.721 |
| Raw model | 1826 | 342.876 | 87.255 | 0.816 | 0.798 | 0.822 |
| Corrected model | 1826 | 342.876 | 87.255 | 0.816 | 0.798 | 0.822 |

## High-flow days and rising limbs

High-flow days are observed discharge at or above the training threshold.
A rising limb is a high-flow day at least 1.5 times the previous day's discharge.

| Series | n | RMSE | MAE | NSE | KGE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| High-flow persistence | 82 | 1909.306 | 1159.002 | 0.013 | 0.540 | 0.315 |
| High-flow raw | 82 | 1504.951 | 944.935 | 0.387 | 0.551 | 0.466 |
| High-flow corrected | 82 | 1504.951 | 944.935 | 0.387 | 0.551 | 0.466 |
| Rising-limb persistence | 23 | 2717.269 | 2124.843 | -0.348 | 0.134 | 0.653 |
| Rising-limb raw | 23 | 1940.009 | 1398.994 | 0.313 | 0.464 | 0.671 |
| Rising-limb corrected | 23 | 1940.009 | 1398.994 | 0.313 | 0.464 | 0.671 |

Flagged one-day spikes in the replay, excluded only from the sensitivity row: 0.

| Series | n | RMSE | MAE | NSE | KGE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw without flagged spikes | 1826 | 342.876 | 87.255 | 0.816 | 0.798 | 0.822 |
| Corrected without flagged spikes | 1826 | 342.876 | 87.255 | 0.816 | 0.798 | 0.822 |

## Annual peaks

| Year | Date | Observed | Raw | Corrected | Persistence | Spike flag |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 2014 | 2014-08-11 | 3866.2 | 4245.452 | 4245.452 | 1960.000 | no |
| 2015 | 2015-08-04 | 6433.1 | 4851.274 | 4851.274 | 868.130 | no |
| 2016 | 2016-08-20 | 5750.9 | 2876.004 | 2876.004 | 4432.860 | no |
| 2017 | 2017-07-27 | 12999.9 | 6457.823 | 6457.823 | 4552.050 | no |
| 2018 | 2018-09-07 | 5051.6 | 1614.699 | 1614.699 | 1841.120 | no |

## Three-day raw forecast

The three-day model inherits the one-day hyperparameters. It does not update the bias corrector.

| Series | n | RMSE | MAE | NSE | KGE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizon 3 raw | 1824 | 533.880 | 140.113 | 0.555 | 0.510 | 0.586 |

## Scheduled refit

Each row trains on every complete day from 1980 through the previous year and scores that year.
The operating replay is still the frozen 1980–2009 model. A positive difference means the refit had a higher KGE.

| Year | Train through | Refit KGE | Frozen corrected KGE | Refit − frozen |
| --- | --- | ---: | ---: | ---: |
| 2015 | 2014-12-31 | 0.937 | 0.918 | 0.019 |
| 2016 | 2015-12-31 | 0.816 | 0.817 | -0.001 |
| 2017 | 2016-12-31 | 0.596 | 0.651 | -0.056 |
| 2018 | 2017-12-31 | 0.875 | 0.910 | -0.035 |

## Published CAMELS-IND LSTM

This is the published CAMELS-IND regional LSTM series. It is not an input to this twin and it is not a held-out competitor: the original regional model may have been trained on this gauge.

| Series | n | RMSE | MAE | NSE | KGE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published LSTM series | 1826 | 367.110 | 107.473 | 0.789 | 0.775 | 0.795 |

## What these scores do not show

- They do not show live synchronization with the Brahmani.
- They do not show pixel flood extent. Sentinel-1 catchment water fraction is a separate state and is empty unless a scene table has been acquired.
- On all days, persistence has the higher KGE because a one-day lag already matches the mean and the variance. The raw model has the lower RMSE and the higher NSE. The useful comparison for floods is the high-flow and rising-limb block, where persistence collapses.
- The one-day spike rule compares a day with both neighbours. 27 July 2017 is not flagged, because 28 July is also extreme. Both days remain in the main scores.
- Annual peaks are still under-predicted. A high NSE on all days does not mean the flood peak is reproduced.

