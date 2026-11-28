"""Paths and the locked study gauge: Gomlai, on the Brahmani."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "CAMELS_IND_All_Catchments"
ARTIFACTS = ROOT / "backend" / "artifacts"

GAUGE_ID = "7007"
SHAPE_ID = "07007"
SEQ_LEN = 14
HORIZONS = (1, 2, 3)
ERROR_WINDOW = 7
ALPHA_GRID = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75)

TRAIN = (1980, 2013)
VAL = (2014, 2016)
TEST = (2017, 2018)

# Sentinel-1 IW scenes that intersect the gauge during the July 2017 high flow.
SENTINEL_PASSES = (
    {"date": "2017-07-23", "satellite": "Sentinel-1A", "days_from_peak": -4},
    {"date": "2017-07-30", "satellite": "Sentinel-1A", "days_from_peak": 3},
    {"date": "2017-08-04", "satellite": "Sentinel-1A", "days_from_peak": 8},
    {"date": "2017-08-11", "satellite": "Sentinel-1A", "days_from_peak": 15},
)
