"""Draw the system diagram and the training curves used in the project report.

The networks are retrained with the same seeds as the saved run. Weight files are
left untouched. Validation losses are checked against the run that produced the
GRU, CNN and ridge scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from backend.app.data_prep import prepare
from backend.app.model import FlowCNN, FlowGRU
from backend.app.train import fit_network, train_model, train_ridge
from backend.app.extra_models import _training_tensors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "backend" / "artifacts" / "figures"
TEAL = "#0E6B6B"
INK = "#1C2B24"
MUTED = "#526158"
PALE = "#F4F7F5"
WASH = "#E7F3F1"
SAND = "#F7F1E4"
ROSE = "#9F3A3A"

GRU_VAL = [
    0.23483, 0.22425, 0.22213, 0.23216, 0.23168, 0.22767,
    0.22446, 0.24236, 0.23451, 0.22327, 0.23428,
]
CNN_VAL = [
    0.31588, 0.27604, 0.25725, 0.25139, 0.24254, 0.24372, 0.23953,
    0.23385, 0.24368, 0.23069, 0.23913, 0.23587, 0.22733, 0.23066,
    0.23061, 0.23330, 0.23713, 0.23567, 0.23527, 0.23501, 0.23839,
]
RIDGE_VAL = [0.25863, 0.25863, 0.25853, 0.25796, 0.25504, 0.26390]


def _font() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def _box(ax, x, y, w, h, title, body, face):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.35",
            facecolor=face,
            edgecolor=TEAL,
            linewidth=1.15,
        )
    )
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="top", fontsize=8.5, color=TEAL, fontweight="bold")
    ax.text(x + w / 2, y + (h * 0.40), body, ha="center", va="center", fontsize=7.2, color=INK, linespacing=1.28)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.15,
            color=TEAL,
            shrinkA=0,
            shrinkB=0,
        )
    )


def draw_architecture(path: Path) -> None:
    _font()
    fig, ax = plt.subplots(figsize=(6.7, 7.55), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.text(32, 97.6, "Forecast twin", ha="center", va="center", fontsize=10, color=TEAL, fontweight="bold")
    ax.text(83, 97.6, "Flood map", ha="center", va="center", fontsize=10, color=TEAL, fontweight="bold")

    _box(ax, 2, 82.2, 60, 13.2, "CAMELS-IND, gauge 7007", "Daily discharge and catchment rainfall\nSite, river, basin, area, outline\nGomlai, Brahmani River", PALE)
    _box(ax, 66, 82.2, 32, 13.2, "Sentinel-1 and JRC", "RTC VV, 25 km buffer\nPasses that cover Gomlai\nOccurrence above 50 removed", SAND)
    _arrow(ax, 32, 82.2, 32, 78.6)
    _arrow(ax, 82, 82.2, 82, 78.6)

    _box(ax, 2, 63.2, 60, 15.2, "Prepare the record", "Drop negatives and isolated spikes\nFill gaps of 1 to 3 days\n14 days, 6 inputs, 3 targets\nTrain, validation, and test splits", WASH)
    _box(ax, 66, 63.2, 32, 15.2, "Water mask", "Median filter, Otsu on VV\nDrop the permanent channel\nKeep areas of 0.05 km² or more", SAND)
    _arrow(ax, 32, 63.2, 32, 59.4)
    _arrow(ax, 82, 63.2, 82, 47.6)

    _box(ax, 2.0, 46.2, 14.2, 13.0, "LSTM", "128 units\n1 layer\nThe twin", WASH)
    _box(ax, 17.4, 46.2, 14.2, 13.0, "GRU", "128 units\n1 layer\nSame head", PALE)
    _box(ax, 32.8, 46.2, 14.2, 13.0, "Temp. CNN", "2 layers, 64\nkernel of 3 days\nthen a mean", PALE)
    _box(ax, 48.2, 46.2, 13.8, 13.0, "Ridge", "84 inputs\npenalty fit on\n2014-2016", PALE)
    for x in (9.1, 24.5, 39.9, 55.1):
        _arrow(ax, x, 46.2, x, 42.6)

    _box(
        ax, 2, 26.2, 60, 16.2, "Replay, 2017-2018",
        "Read the gauge every day\nTwin adds 0.15 times recent error\nPersistence and open loop scored too\nWarning 1,658    Danger 3,318 m³/s",
        WASH,
    )
    _box(ax, 66, 26.2, 32, 16.2, "flood.geojson", "35.67 km² of flood water\n30 July and 11 August\nShown on those dates", SAND)
    _arrow(ax, 32, 26.2, 32, 22.2)
    _arrow(ax, 82, 26.2, 70, 22.2)

    _box(
        ax, 14, 6.4, 72, 15.6, "FastAPI, then the React dashboard",
        "Port 8000 serves /api/dashboard\nVite on port 5173 proxies that route\nStage, hydrograph, and Leaflet map",
        PALE,
    )

    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _style_axis(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=8)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel("Mean squared error", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#D5E0DA")
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#E4EBE6", linewidth=0.8)


def plot_network(path: Path, title: str, block: dict) -> None:
    _font()
    fig, ax = plt.subplots(figsize=(6.45, 3.7), dpi=180)
    epochs = block["epochs"]
    ax.plot(epochs, block["train"], color=INK, linewidth=1.8, label="Training")
    ax.plot(epochs, block["val"], color=TEAL, linewidth=1.8, label="Validation")
    best = block["best_epoch"]
    ax.axvline(best, color=ROSE, linewidth=1.0, linestyle="--", label=f"Kept epoch {best}")
    ax.scatter([best], [block["val"][best - 1]], color=ROSE, s=28, zorder=3)
    _style_axis(ax, title, "Epoch")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overlay(path: Path, blocks: dict[str, dict]) -> None:
    _font()
    fig, ax = plt.subplots(figsize=(6.45, 3.7), dpi=180)
    colours = {"lstm": INK, "gru": TEAL, "cnn": "#C47B2B"}
    labels = {"lstm": "LSTM", "gru": "GRU", "cnn": "Temporal CNN"}
    for name, block in blocks.items():
        ax.plot(block["epochs"], block["val"], color=colours[name], linewidth=1.8, label=labels[name])
        best = block["best_epoch"]
        ax.scatter([best], [block["val"][best - 1]], color=colours[name], s=28, zorder=3)
    _style_axis(ax, "Validation loss", "Epoch")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ridge(path: Path, block: dict) -> None:
    _font()
    fig, ax = plt.subplots(figsize=(6.45, 3.7), dpi=180)
    lambdas = [float(value) for value in block["lambda"]]
    ax.plot(lambdas, block["val"], color=TEAL, linewidth=1.8, marker="o", markersize=5.5)
    chosen = float(block["best_lambda"])
    chosen_loss = block["val"][lambdas.index(chosen)]
    ax.scatter([chosen], [chosen_loss], color=ROSE, s=42, zorder=3)
    ax.annotate(
        "chosen",
        (chosen, chosen_loss),
        textcoords="offset points",
        xytext=(-36, 12),
        ha="right",
        fontsize=8,
        color=ROSE,
    )
    ax.set_xscale("log")
    ax.set_xticks(lambdas)
    ax.set_xticklabels(["0.1", "1", "10", "100", "1,000", "10,000"])
    _style_axis(ax, "Ridge regression", "Penalty")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def redraw() -> None:
    payload = json.loads((OUT / "training_history.json").read_text(encoding="utf-8"))
    draw_architecture(OUT / "architecture.png")
    plot_network(OUT / "training_lstm.png", "LSTM", payload["lstm"])
    plot_network(OUT / "training_gru.png", "GRU", payload["gru"])
    plot_network(OUT / "training_cnn.png", "Temporal CNN", payload["cnn"])
    plot_overlay(
        OUT / "training_validation.png",
        {"lstm": payload["lstm"], "gru": payload["gru"], "cnn": payload["cnn"]},
    )
    plot_ridge(OUT / "training_ridge.png", payload["ridge"])
    print(f"Redrew figures in {OUT}", flush=True)


def _same(found: list[float], expected: list[float]) -> bool:
    if len(found) != len(expected):
        return False
    return all(abs(a - b) < 5e-5 for a, b in zip(found, expected))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    draw_architecture(OUT / "architecture.png")
    print(f"Wrote {OUT / 'architecture.png'}", flush=True)

    print("Cleaning Gomlai rainfall and flow...", flush=True)
    bundle = prepare()
    lstm_history: dict = {}
    train_model(bundle, lstm_history)

    torch.manual_seed(7)
    np.random.seed(7)
    means, stds, inputs, targets, val_inputs, val_targets = _training_tensors(bundle)
    torch.manual_seed(7)
    gru_history: dict = {}
    fit_network(FlowGRU(), inputs, targets, val_inputs, val_targets, "gru", gru_history)
    torch.manual_seed(11)
    cnn_history: dict = {}
    fit_network(FlowCNN(), inputs, targets, val_inputs, val_targets, "cnn", cnn_history)
    ridge_history: dict = {}
    train_ridge(inputs, targets, val_inputs, val_targets, ridge_history)

    if not _same(gru_history["val"], GRU_VAL):
        raise SystemExit(f"GRU validation curve changed: {gru_history['val']}")
    if not _same(cnn_history["val"], CNN_VAL):
        raise SystemExit(f"CNN validation curve changed: {cnn_history['val']}")
    if not _same(ridge_history["val"], RIDGE_VAL):
        raise SystemExit(f"Ridge validation curve changed: {ridge_history['val']}")

    plot_network(OUT / "training_lstm.png", "LSTM", lstm_history)
    plot_network(OUT / "training_gru.png", "GRU", gru_history)
    plot_network(OUT / "training_cnn.png", "Temporal CNN", cnn_history)
    plot_overlay(OUT / "training_validation.png", {"lstm": lstm_history, "gru": gru_history, "cnn": cnn_history})
    plot_ridge(OUT / "training_ridge.png", ridge_history)

    payload = {
        "rows": {"train": int(len(inputs)), "validation": int(len(val_inputs))},
        "lstm": lstm_history,
        "gru": gru_history,
        "cnn": cnn_history,
        "ridge": ridge_history,
        "note": (
            "Loss is mean squared error on the standardised 1, 2 and 3 day targets. "
            "Training and validation losses are computed on the full split after each epoch. "
            "The kept weights are the epoch with the lowest validation loss. "
            "Ridge has no epochs; the curve is the validation loss of each penalty."
        ),
    }
    (OUT / "training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
