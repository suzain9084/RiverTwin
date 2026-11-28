"""Train the Gomlai LSTM and stop when the 2014–2016 forecasts stop improving."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from backend.app.config import TRAIN, VAL
from backend.app.data_prep import year_mask
from backend.app.model import FlowLSTM, feature_matrix, fit_scaler, make_tensors, valid_issue_indices


def train_model(bundle: dict) -> tuple[FlowLSTM, np.ndarray, np.ndarray]:
    torch.manual_seed(7)
    np.random.seed(7)
    features = feature_matrix(bundle)
    if features.shape[1] != 6:
        raise RuntimeError(f"Expected 6 features, got {features.shape[1]}.")
    flow = bundle["flow"]
    train_rows = year_mask(bundle["dates"], *TRAIN)
    val_rows = year_mask(bundle["dates"], *VAL)
    means, stds = fit_scaler(features, np.where(train_rows)[0])
    train_idx = valid_issue_indices(features, flow, train_rows)
    val_idx = valid_issue_indices(features, flow, val_rows)
    if len(train_idx) < 1000:
        raise RuntimeError(f"Only {len(train_idx)} training days survived cleaning.")
    inputs, targets = make_tensors(features, flow, train_idx, means, stds)
    val_inputs, val_targets = make_tensors(features, flow, val_idx, means, stds)

    model = FlowLSTM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    patience = 0
    for epoch in range(1, 51):
        model.train()
        order = torch.randperm(len(inputs))
        for start in range(0, len(inputs), 64):
            batch = order[start : start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(inputs[batch]), targets[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_inputs), val_targets))
        print(f"epoch {epoch:02d}  val_loss {val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    print(f"training days {len(train_idx)}  validation days {len(val_idx)}  best val loss {best_loss:.5f}", flush=True)
    return model, means, stds
