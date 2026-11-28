"""PyTorch LSTM that forecasts Gomlai flow 1, 2 and 3 days ahead."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from backend.app.config import HORIZONS, SEQ_LEN


class FlowLSTM(nn.Module):
    def __init__(self, n_features: int = 6, hidden: int = 128, horizons: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, horizons)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(inputs)
        return self.head(output[:, -1, :])


def feature_matrix(bundle: dict) -> np.ndarray:
    """Columns: 1-day rain, 3-day rain, 7-day rain, flow, sin(doy), cos(doy)."""
    return np.column_stack(
        [
            bundle["rain_1"],
            bundle["rain_3"],
            bundle["rain_7"],
            bundle["flow"],
            bundle["calendar"],
        ]
    )


def fit_scaler(features: np.ndarray, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(features.shape[1], dtype=float)
    stds = np.ones(features.shape[1], dtype=float)
    for column in range(4):
        values = features[train_rows, column]
        values = values[np.isfinite(values)]
        means[column] = float(values.mean())
        stds[column] = float(values.std()) or 1.0
    return means, stds


def valid_issue_indices(features: np.ndarray, flow: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Issue days whose 14-day input and 3-day target sit inside `allowed` and are finite."""
    last = len(flow) - max(HORIZONS)
    chosen = []
    for index in range(SEQ_LEN - 1, last):
        window = slice(index - SEQ_LEN + 1, index + 1)
        targets = [index + horizon for horizon in HORIZONS]
        if not allowed[window].all() or not all(allowed[target] for target in targets):
            continue
        block = features[window]
        if not np.isfinite(block).all():
            continue
        if not all(np.isfinite(flow[target]) for target in targets):
            continue
        chosen.append(index)
    return np.asarray(chosen, dtype=int)


def make_tensors(
    features: np.ndarray,
    flow: np.ndarray,
    indices: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = np.empty((len(indices), SEQ_LEN, features.shape[1]), dtype=np.float32)
    targets = np.empty((len(indices), len(HORIZONS)), dtype=np.float32)
    for row, index in enumerate(indices):
        window = features[index - SEQ_LEN + 1 : index + 1]
        inputs[row] = (window - means) / stds
        for column, horizon in enumerate(HORIZONS):
            targets[row, column] = (flow[index + horizon] - means[3]) / stds[3]
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def predict_from_flow(
    model: FlowLSTM,
    bundle: dict,
    flow: np.ndarray,
    index: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray | None:
    """Forecast the next 1–3 days from the flow history supplied by the caller."""
    start = index - SEQ_LEN + 1
    if start < 0:
        return None
    window_flow = flow[start : index + 1]
    if not np.isfinite(window_flow).all():
        return None
    rain = np.column_stack([bundle["rain_1"], bundle["rain_3"], bundle["rain_7"]])[start : index + 1]
    if not np.isfinite(rain).all():
        return None
    raw = np.column_stack([rain, window_flow, bundle["calendar"][start : index + 1]])
    normalised = ((raw - means) / stds).astype(np.float32)
    model.eval()
    with torch.no_grad():
        scaled = model(torch.from_numpy(normalised).unsqueeze(0)).numpy()[0]
    return np.maximum(scaled * stds[3] + means[3], 0.0)
