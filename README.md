# Gomlai flood digital twin

A historical digital twin of the Gomlai catchment (CAMELS-IND gauge `07007`) on the Brahmani River. The twin keeps a ledger of observations, forecasts, residuals, and corrections, and it advances only in time order.

It is a replay of 1980–2018. It is not a live connection to the river.

## What it does

1. Loads the Gomlai forcings, discharge, attributes, and catchment polygon.
2. Trains a one-day LightGBM discharge model on 1980–2009.
3. Chooses a seasonal bias corrector on 2010–2013.
4. Walks 2010–2013 and then 2014–2018 one day at a time: issue a forecast, admit the observation, record the residual, update the observed state, update the bias.
5. Scores persistence, the raw forecast, and the corrected forecast, including high-flow days and annual peaks.
6. Writes SQLite, figures, and `docs/experimental_results.md`.
7. Opens a Streamlit dashboard on those files.

Sentinel-1 water fraction is a separate clock. It stays empty until a real scene table is available. The code that would build that table on Google Earth Engine is in `acquisition/gee_sentinel.py`. It does not invent scenes.

## Install

```bash
python -m pip install -r requirements.txt
```

The CAMELS-IND files are expected at `data/CAMELS_IND_All_Catchments/`.

## Run

```bash
python main.py
python -m pytest tests -q
python -m streamlit run visualization/dashboard.py
```

Optional satellite acquisition, after `earthengine authenticate` in this same Python environment:

```bash
python -m pip install earthengine-api
python main.py --gee
```

## Outputs

| Path | Contents |
| --- | --- |
| `outputs/twin.sqlite` | Observations, states, predictions, corrections, residuals |
| `outputs/replay_daily.csv` | 2014–2018 daily table used by the dashboard |
| `outputs/evaluation.json` | Scores |
| `outputs/figures/` | Hydrograph, residuals, scatter |
| `docs/experimental_results.md` | The same scores, written by the run |
| `docs/methodology.md` | Methods |
| `docs/phase1_feasibility_and_architecture.md` | Data limits and the design that this code follows |

## Layout

`acquisition/` reads CAMELS-IND and, optionally, Earth Engine. `preprocessing/` builds causal features and aligns scenes to days. `digital_twin/` is the clock, the bias corrector, and the ledger writer. `models/` trains and scores. `visualization/dashboard.py` only reads outputs.

## Limits

Discharge at Gomlai is missing from February 2019 through December 2020, so the replay stops at the end of 2018. Gomlai is a middle-reach gauge, not the Brahmani delta. The published CAMELS-IND LSTM file, if present, is scored only as a reference hindcast. Dataset citation: Mangukiya, N. K. and Sharma, A., CAMELS-IND, Earth System Science Data, 2025.
