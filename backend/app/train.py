"""Train the Gomlai LSTM and stop when the 2014–2016 forecasts stop improving."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from backend.app.config import TRAIN, VAL
from backend.app.data_prep import year_mask
from backend.app.model import FlowLSTM, feature_matrix, fit_scaler, make_tensors, valid_issue_indices


def _mean_loss(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, loss_fn: nn.Module) -> float:
    """Mean squared error on a whole split. Called after the weight update, with no gradient."""
    total = 0.0
    seen = 0
    for start in range(0, len(inputs), 256):
        batch_x = inputs[start : start + 256]
        batch_y = targets[start : start + 256]
        total += float(loss_fn(model(batch_x), batch_y)) * len(batch_x)
        seen += len(batch_x)
    return total / seen


def fit_network(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    val_inputs: torch.Tensor,
    val_targets: torch.Tensor,
    name: str,
    history: dict | None = None,
) -> nn.Module:
    """AdamW, the same early stop as the LSTM, and the weights with the best validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    best_epoch = 0
    patience = 0
    train_trace: list[float] = []
    val_trace: list[float] = []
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
            train_loss = _mean_loss(model, inputs, targets, loss_fn)
            val_loss = _mean_loss(model, val_inputs, val_targets, loss_fn)
        train_trace.append(train_loss)
        val_trace.append(val_loss)
        print(f"{name} epoch {epoch:02d}  train_loss {train_loss:.5f}  val_loss {val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    print(f"{name} best val loss {best_loss:.5f}", flush=True)
    if history is not None:
        history.clear()
        history.update(
            {
                "epochs": list(range(1, len(val_trace) + 1)),
                "train": [round(value, 5) for value in train_trace],
                "val": [round(value, 5) for value in val_trace],
                "best_epoch": best_epoch,
                "best_val": round(best_loss, 5),
                "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            }
        )
    return model


def solve_ridge(inputs: np.ndarray, targets: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Multi-output ridge. The bias column is not penalised."""
    rows, features = inputs.shape
    design = np.concatenate([inputs, np.ones((rows, 1))], axis=1)
    penalty = np.eye(features + 1) * lam
    penalty[-1, -1] = 0.0
    gram = design.T @ design + penalty
    coef = np.linalg.solve(gram, design.T @ targets)
    return coef[:-1], coef[-1]


def train_ridge(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    val_inputs: torch.Tensor,
    val_targets: torch.Tensor,
    history: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    train_x = inputs.numpy().reshape(len(inputs), -1)
    train_y = targets.numpy()
    val_x = val_inputs.numpy().reshape(len(val_inputs), -1)
    val_y = val_targets.numpy()
    best_loss = float("inf")
    best = None
    chosen = 0.0
    lambdas: list[float] = []
    losses: list[float] = []
    for lam in (0.1, 1.0, 10.0, 100.0, 1000.0, 10_000.0):
        weight, bias = solve_ridge(train_x, train_y, lam)
        residual = val_x @ weight + bias - val_y
        loss = float(np.mean(residual**2))
        lambdas.append(lam)
        losses.append(loss)
        print(f"ridge lambda {lam:g}  val_loss {loss:.5f}", flush=True)
        if loss < best_loss:
            best_loss = loss
            best = (weight.astype(np.float64), bias.astype(np.float64))
            chosen = lam
    assert best is not None
    print(f"ridge lambda {chosen:g}  best val loss {best_loss:.5f}", flush=True)
    if history is not None:
        history.clear()
        history.update(
            {
                "lambda": lambdas,
                "val": [round(value, 5) for value in losses],
                "best_lambda": chosen,
                "best_val": round(best_loss, 5),
                "coefficients": int(best[0].size + best[1].size),
            }
        )
    return best[0], best[1], chosen


def train_model(bundle: dict, history: dict | None = None) -> tuple[FlowLSTM, np.ndarray, np.ndarray]:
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
    print(f"training days {len(train_idx)}  validation days {len(val_idx)}", flush=True)
    model = fit_network(FlowLSTM(), inputs, targets, val_inputs, val_targets, "lstm", history)
    return model, means, stds
