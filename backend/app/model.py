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


class FlowGRU(nn.Module):
    """Same multi-day head as the LSTM, with a GRU in place of the LSTM cell."""

    def __init__(self, n_features: int = 6, hidden: int = 128, horizons: int = 3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, horizons)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(inputs)
        return self.head(output[:, -1, :])


class FlowCNN(nn.Module):
    """1D convolution over the 14-day window, then a 1–3 day head."""

    def __init__(self, n_features: int = 6, channels: int = 64, horizons: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(channels, horizons)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(inputs.transpose(1, 2))
        return self.head(hidden.mean(dim=2))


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


def window_matrix(
    bundle: dict,
    flow: np.ndarray,
    index: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray | None:
    """The 14-day input on the day `index` is known, scaled the same way as training."""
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
    return ((raw - means) / stds).astype(np.float32)


def predict_from_flow(
    model: nn.Module,
    bundle: dict,
    flow: np.ndarray,
    index: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray | None:
    """Forecast the next 1–3 days from the flow history supplied by the caller."""
    normalised = window_matrix(bundle, flow, index, means, stds)
    if normalised is None:
        return None
    model.eval()
    with torch.no_grad():
        scaled = model(torch.from_numpy(normalised).unsqueeze(0)).numpy()[0]
    return np.maximum(scaled * stds[3] + means[3], 0.0)


def predict_ridge(
    weight: np.ndarray,
    bias: np.ndarray,
    bundle: dict,
    flow: np.ndarray,
    index: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray | None:
    normalised = window_matrix(bundle, flow, index, means, stds)
    if normalised is None:
        return None
    scaled = normalised.reshape(-1) @ weight + bias
    return np.maximum(scaled * stds[3] + means[3], 0.0)
