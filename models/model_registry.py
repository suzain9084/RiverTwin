"""Save the fitted booster and the exact feature list used to train it."""

from __future__ import annotations

import json
from pathlib import Path

from models.forecasting import LogDischargeModel


def save_model(model: LogDischargeModel, path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.regressor.booster_.save_model(str(path))
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
