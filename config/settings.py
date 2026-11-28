"""Fixed paths, dates, and modelling choices for the Gomlai twin.

Dates and the high-flow rule are part of the experimental design. They are
not adjusted after looking at 2014–2018 scores.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    gauge_id: str = "07007"
    streamflow_column: str = "7007"
    train_start: str = "1980-01-01"
    train_end: str = "2009-12-31"
    val_start: str = "2010-01-01"
    val_end: str = "2013-12-31"
    replay_start: str = "2014-01-01"
    replay_end: str = "2018-12-31"
    series_start: str = "1980-01-01"
    series_end: str = "2020-12-31"
    horizon_primary: int = 1
    horizon_secondary: int = 3
    high_flow_quantile: float = 0.95
    api_decay: float = 0.9
    random_state: int = 42
    # If the best validation KGE improves on the raw model by less than this,
    # the bias cap stays at 0. Set before the test replay.
    bias_kge_margin: float = 0.005
    monsoon_months: tuple[int, ...] = (6, 7, 8, 9)
    output_dir: Path | None = None

    @property
    def camels_root(self) -> Path:
        return self.project_root / "data" / "CAMELS_IND_All_Catchments"

    @property
    def outputs(self) -> Path:
        return self.output_dir if self.output_dir is not None else self.project_root / "outputs"

    @property
    def db_path(self) -> Path:
        return self.outputs / "twin.sqlite"

    @property
    def model_dir(self) -> Path:
        return self.outputs / "model"

    @property
    def figure_dir(self) -> Path:
        return self.outputs / "figures"

    @property
    def scene_cache(self) -> Path:
        return self.project_root / "data" / "satellite" / "gomlai_s1_scenes.csv"

    @property
    def catchment_shp(self) -> Path:
        return (
            self.camels_root
            / "shapefiles_catchment"
            / "07_brahmani_baitarni"
            / "07_brahmani_baitarni_catchments.shp"
        )

    @property
    def station_shp(self) -> Path:
        return (
            self.camels_root
            / "shapefiles_catchment"
            / "07_brahmani_baitarni"
            / "07_brahmani_baitarni_stations.shp"
        )

    @property
    def model_version(self) -> str:
        return f"lgbm-{self.gauge_id}-h1-{self.train_start[:4]}-{self.train_end[:4]}"


def get_settings(**overrides) -> Settings:
    base = Settings()
    if not overrides:
        return base
    return replace(base, **overrides)
