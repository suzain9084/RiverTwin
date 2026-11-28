"""Static figures written by the replay, from the replay table only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_figures(daily: pd.DataFrame, destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    paths = [
        _hydrograph(frame.loc["2017-06-01":"2017-09-30"], destination / "hydrograph_2017_monsoon.png"),
        _residuals(frame, destination / "residual_30day.png"),
        _scatter(frame, destination / "scatter_replay.png"),
    ]
    return [str(path) for path in paths]


def _hydrograph(frame: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    axes[0].bar(frame.index, frame["prcp"], color="#4C78A8", width=1.0)
    axes[0].set_ylabel("Rain (mm/day)")
    axes[0].set_title("Gomlai, June–September 2017")
    axes[1].plot(frame.index, frame["q_obs"], color="#1C2830", label="Observed", linewidth=1.4)
    axes[1].plot(frame.index, frame["q_raw"], color="#E07A3D", label="Raw forecast", linewidth=1.1)
    axes[1].plot(frame.index, frame["q_corrected"], color="#1F7A4D", label="Corrected forecast", linewidth=1.1)
    axes[1].plot(frame.index, frame["q_persistence"], color="#8A8F93", label="Persistence", linewidth=0.9)
    axes[1].set_ylabel("Discharge (m³/s)")
    axes[1].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _residuals(frame: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4))
    raw = frame["residual_raw"].rolling(30, min_periods=10).mean()
    corrected = frame["residual_corrected"].rolling(30, min_periods=10).mean()
    ax.plot(frame.index, raw, color="#E07A3D", label="Raw residual, 30-day mean")
    ax.plot(frame.index, corrected, color="#1F7A4D", label="Corrected residual, 30-day mean")
    ax.axhline(0, color="#1C2830", linewidth=0.6)
    ax.set_ylabel("Forecast − observed (m³/s)")
    ax.set_title("Replay residual, 2014–2018")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _scatter(frame: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(frame["q_obs"], frame["q_raw"], s=8, alpha=0.35, c="#E07A3D", label="Raw")
    ax.scatter(frame["q_obs"], frame["q_corrected"], s=8, alpha=0.35, c="#1F7A4D", label="Corrected")
    limit = float(np_max(frame[["q_obs", "q_raw", "q_corrected"]]))
    ax.plot([0, limit], [0, limit], color="#1C2830", linewidth=0.8)
    ax.set_xlabel("Observed discharge (m³/s)")
    ax.set_ylabel("Forecast discharge (m³/s)")
    ax.set_title("Replay forecasts")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def np_max(frame: pd.DataFrame) -> float:
    return float(frame.max().max())
