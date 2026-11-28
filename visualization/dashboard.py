"""Streamlit view of the Gomlai replay.

The page reads files written by `python main.py`. It does not recompute
forecasts and it does not contain stand-in discharge values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.maps import gauge_coordinates, load_geojson

OUTPUTS = ROOT / "outputs"
DAILY_PATH = OUTPUTS / "replay_daily.csv"
EVAL_PATH = OUTPUTS / "evaluation.json"
MAP_PATH = OUTPUTS / "catchment_07007.geojson"
SYSTEM_PATH = OUTPUTS / "physical_system.json"


def main() -> None:
    st.set_page_config(page_title="Gomlai flood digital twin", layout="wide")
    st.title("Gomlai flood digital twin")
    st.caption(
        "Historical replay of CAMELS-IND gauge 07007 on the Brahmani. "
        "This is not a live connection to the river."
    )
    if not DAILY_PATH.exists() or not EVAL_PATH.exists():
        st.error("The replay outputs are not in `outputs/`. From the project root, run `python main.py`.")
        st.stop()

    daily = _load_daily()
    evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    system = json.loads(SYSTEM_PATH.read_text(encoding="utf-8")) if SYSTEM_PATH.exists() else {}
    geojson = load_geojson(MAP_PATH)

    start_default = daily["date"].min().date()
    end_default = daily["date"].max().date()
    window = st.slider(
        "Replay window",
        min_value=start_default,
        max_value=end_default,
        value=(start_default, end_default),
        format="YYYY-MM-DD",
    )
    view = daily.loc[(daily["date"].dt.date >= window[0]) & (daily["date"].dt.date <= window[1])].copy()

    overview, hydrology, satellite, state, feedback, monitoring = st.tabs(
        ["Geography", "Hydrology", "Satellite", "Digital state", "Feedback", "System"]
    )
    with overview:
        _geography(geojson, system)
    with hydrology:
        _hydrology(view, evaluation)
    with satellite:
        _satellite(view, evaluation)
    with state:
        _state(view, evaluation)
    with feedback:
        _feedback(view, evaluation)
    with monitoring:
        _monitoring(evaluation)


@st.cache_data
def _load_daily() -> pd.DataFrame:
    frame = pd.read_csv(DAILY_PATH, parse_dates=["date"])
    return frame.sort_values("date")


def _geography(geojson: dict, system: dict) -> None:
    lon, lat = gauge_coordinates(geojson)
    polygon = pdk.Layer(
        "GeoJsonLayer",
        geojson,
        stroked=True,
        filled=True,
        get_fill_color=[11, 58, 91, 70],
        get_line_color=[11, 58, 91, 220],
        line_width_min_pixels=2,
        pickable=True,
    )
    gauge = pdk.Layer(
        "ScatterplotLayer",
        data=[{"position": [lon, lat], "name": system.get("name", "Gomlai")}],
        get_position="position",
        get_fill_color=[180, 60, 40, 220],
        get_radius=6000,
        pickable=True,
    )
    deck = pdk.Deck(
        layers=[polygon, gauge],
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=7),
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={"text": "{name}"},
    )
    st.pydeck_chart(deck)
    elevation = system.get("elevation_m", {})
    columns = st.columns(4)
    columns[0].metric("Area", f"{system.get('area_km2', float('nan')):.0f} km²")
    columns[1].metric("Gauge elevation", f"{elevation.get('gauge', float('nan')):.0f} m")
    columns[2].metric("Mean elevation", f"{elevation.get('mean', float('nan')):.0f} m")
    columns[3].metric("Elevation range", f"{elevation.get('min', float('nan')):.0f}–{elevation.get('max', float('nan')):.0f} m")
    st.write(
        "The polygon and the gauge point are the CAMELS-IND shapefile for 07007, EPSG:4326. "
        "This dataset has no river centerline, so none is drawn. "
        "A DEM hillshade is not shown because no elevation raster has been exported."
    )


def _hydrology(view: pd.DataFrame, evaluation: dict) -> None:
    scores = evaluation["test"]
    columns = st.columns(3)
    columns[0].metric("Replay NSE, raw", _fmt(scores["raw"]["nse"]))
    columns[1].metric("Replay NSE, corrected", _fmt(scores["corrected"]["nse"]))
    columns[2].metric("Replay NSE, persistence", _fmt(scores["persistence"]["nse"]))
    chart = view.set_index("date")[["prcp", "q_obs", "q_raw", "q_corrected", "q_persistence"]]
    st.line_chart(chart[["q_obs", "q_raw", "q_corrected", "q_persistence"]])
    st.bar_chart(chart[["prcp"]])
    st.caption("Discharge is m³/s. Rainfall is mm/day, catchment mean. Persistence is yesterday's observed discharge.")


def _satellite(view: pd.DataFrame, evaluation: dict) -> None:
    status = evaluation["satellite"]["status"]
    st.write(f"Satellite branch status: `{status}`.")
    if view["water_fraction"].notna().sum() == 0:
        st.info(
            "No Sentinel-1 scene table is stored, so the satellite clock has no water fraction. "
            "The hydrological replay does not invent one. Acquire scenes with "
            "`python main.py --gee` after Earth Engine is authenticated, or place a real export at "
            "`data/satellite/gomlai_s1_scenes.csv` and rerun."
        )
        return
    st.line_chart(view.set_index("date")[["water_fraction", "satellite_age_days"]])
    st.caption("Water fraction is the catchment aggregate. Age is days since the last scene. Discharge is not assigned to pixels.")


def _state(view: pd.DataFrame, evaluation: dict) -> None:
    latest = view.iloc[-1]
    columns = st.columns(4)
    columns[0].metric("Observed discharge", _fmt(latest["q_obs"], 1), help=str(latest["date"].date()))
    columns[1].metric("Raw forecast", _fmt(latest["q_raw"], 1))
    columns[2].metric("Corrected forecast", _fmt(latest["q_corrected"], 1))
    age = latest["satellite_age_days"]
    columns[3].metric("Satellite age (days)", "none" if pd.isna(age) else f"{age:.0f}")
    st.subheader("Open forecast at the end of the full replay")
    open_rows = evaluation.get("open_forecast_at_replay_end", [])
    if open_rows:
        st.dataframe(pd.DataFrame(open_rows), hide_index=True)
    else:
        st.write("The replay did not leave an open forecast.")
    st.caption("Observed, raw, and corrected values are separate columns. The open forecast was issued on the last replay day and was not closed against a later observation.")


def _feedback(view: pd.DataFrame, evaluation: dict) -> None:
    bias = evaluation["bias"]
    st.write(
        f"Corrector half-life {bias['half_life_days']} days, cap {bias['cap']}. "
        f"Selection: {bias['selection']}."
    )
    st.write(bias["reason"])
    residual = view.set_index("date")[["residual_raw", "residual_corrected", "bias_monsoon", "bias_other"]]
    st.line_chart(residual[["residual_raw", "residual_corrected"]])
    st.line_chart(residual[["bias_monsoon", "bias_other"]])
    st.caption("Residual is forecast minus observed, in m³/s. Bias is the log1p error state after that day's observation.")
    high = evaluation["test"]
    table = pd.DataFrame(
        [
            {"series": "High-flow raw", **high["high_flow_raw"]},
            {"series": "High-flow corrected", **high["high_flow_corrected"]},
            {"series": "High-flow persistence", **high["high_flow_persistence"]},
        ]
    )
    st.dataframe(table, hide_index=True)
    st.subheader("Annual peaks")
    st.dataframe(pd.DataFrame(high["peaks"]), hide_index=True)


def _monitoring(evaluation: dict) -> None:
    columns = st.columns(3)
    columns[0].metric("Model", evaluation["model_version"])
    columns[1].metric("Last replay day", evaluation["chronology"]["replay"][1])
    columns[2].metric("Satellite", evaluation["satellite"]["status"])
    st.write(
        f"Training window {evaluation['chronology']['train'][0]} to {evaluation['chronology']['train'][1]}. "
        f"Validation {evaluation['chronology']['validation'][0]} to {evaluation['chronology']['validation'][1]}."
    )
    st.write(f"High-flow threshold: {evaluation['high_flow_threshold_m3s']:.1f} m³/s. {evaluation['high_flow_rule']}.")
    refit = pd.DataFrame(evaluation["annual_refit"])
    if not refit.empty:
        st.subheader("Scheduled refit comparison")
        st.dataframe(refit, hide_index=True)
    lstm = evaluation.get("published_lstm", {})
    if "metrics" in lstm:
        st.subheader("Published LSTM reference")
        st.write(lstm["note"])
        st.dataframe(pd.DataFrame([lstm["metrics"]]), hide_index=True)
    st.caption("Counts and the full ledger are in `outputs/twin.sqlite`. This page reads the evaluation file produced by the same run as the charts.")


def _fmt(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    main()
else:
    main()
