"""SQLite ledger of observations, states, predictions, and corrections."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = """
CREATE TABLE catchment (
    gauge_id TEXT PRIMARY KEY,
    name TEXT,
    river TEXT,
    basin TEXT,
    lat REAL,
    lon REAL,
    area_km2 REAL,
    attributes_json TEXT NOT NULL
);

CREATE TABLE observations (
    id INTEGER PRIMARY KEY,
    phase TEXT NOT NULL,
    source TEXT NOT NULL,
    variable TEXT NOT NULL,
    obs_time TEXT NOT NULL,
    value REAL,
    unit TEXT NOT NULL,
    spatial_support TEXT NOT NULL,
    provenance TEXT NOT NULL,
    recorded_seq INTEGER NOT NULL,
    UNIQUE(source, variable, obs_time)
);

CREATE TABLE satellite_scenes (
    scene_id TEXT PRIMARY KEY,
    acquired_time TEXT NOT NULL,
    orbit_pass TEXT,
    vv_mean_db REAL,
    vh_mean_db REAL,
    water_fraction REAL,
    inundated_km2 REAL,
    permanent_water_fraction REAL,
    slope_mask_max_deg REAL,
    vv_drop_db REAL,
    provenance TEXT NOT NULL
);

CREATE TABLE model_versions (
    version_id TEXT PRIMARY KEY,
    algorithm TEXT NOT NULL,
    train_start TEXT NOT NULL,
    train_end TEXT NOT NULL,
    params_json TEXT NOT NULL,
    features_json TEXT NOT NULL,
    val_nse REAL,
    val_kge REAL,
    val_rmse REAL,
    artifact_path TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE digital_states (
    id INTEGER PRIMARY KEY,
    phase TEXT NOT NULL,
    state_time TEXT NOT NULL,
    kind TEXT NOT NULL,
    variable TEXT NOT NULL,
    value REAL,
    unit TEXT,
    source TEXT,
    model_version TEXT,
    note TEXT,
    recorded_seq INTEGER NOT NULL
);

CREATE TABLE predictions (
    id INTEGER PRIMARY KEY,
    phase TEXT NOT NULL,
    issued_time TEXT NOT NULL,
    target_time TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    target_variable TEXT NOT NULL,
    raw_value REAL NOT NULL,
    model_version TEXT NOT NULL,
    feature_time TEXT NOT NULL,
    recorded_seq INTEGER NOT NULL,
    UNIQUE(phase, target_time, horizon_days, model_version)
);

CREATE TABLE corrections (
    id INTEGER PRIMARY KEY,
    prediction_id INTEGER NOT NULL,
    season TEXT NOT NULL,
    bias_monsoon_before REAL NOT NULL,
    bias_other_before REAL NOT NULL,
    bias_monsoon_after REAL NOT NULL,
    bias_other_after REAL NOT NULL,
    corrected_value REAL NOT NULL,
    half_life_days REAL NOT NULL,
    cap REAL NOT NULL,
    observation_present INTEGER NOT NULL,
    FOREIGN KEY(prediction_id) REFERENCES predictions(id)
);

CREATE TABLE residuals (
    id INTEGER PRIMARY KEY,
    prediction_id INTEGER NOT NULL,
    observed_value REAL,
    residual_raw REAL,
    residual_corrected REAL,
    abs_raw REAL,
    abs_corrected REAL,
    FOREIGN KEY(prediction_id) REFERENCES predictions(id)
);

CREATE TABLE replay_log (
    id INTEGER PRIMARY KEY,
    phase TEXT NOT NULL,
    step_date TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT,
    recorded_seq INTEGER NOT NULL
);

CREATE TABLE system_status (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TwinDB:
    """One connection, one monotonically increasing recorded_seq."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._seq = 0

    def close(self) -> None:
        self._conn.close()

    def commit(self) -> None:
        self._conn.commit()

    def init_schema(self) -> None:
        self._conn.executescript(SCHEMA)
        self.commit()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def insert_catchment(self, row: dict) -> None:
        self._conn.execute(
            """
            INSERT INTO catchment
            (gauge_id, name, river, basin, lat, lon, area_km2, attributes_json)
            VALUES (:gauge_id, :name, :river, :basin, :lat, :lon, :area_km2, :attributes_json)
            """,
            row,
        )

    def insert_model_version(self, row: dict) -> None:
        payload = dict(row)
        payload.setdefault("created_at", utc_now())
        self._conn.execute(
            """
            INSERT INTO model_versions (
                version_id, algorithm, train_start, train_end, params_json,
                features_json, val_nse, val_kge, val_rmse, artifact_path, created_at
            ) VALUES (
                :version_id, :algorithm, :train_start, :train_end, :params_json,
                :features_json, :val_nse, :val_kge, :val_rmse, :artifact_path, :created_at
            )
            """,
            payload,
        )

    def insert_observation(self, row: dict) -> bool:
        payload = dict(row)
        payload["recorded_seq"] = self._next_seq()
        try:
            self._conn.execute(
                """
                INSERT INTO observations (
                    phase, source, variable, obs_time, value, unit,
                    spatial_support, provenance, recorded_seq
                ) VALUES (
                    :phase, :source, :variable, :obs_time, :value, :unit,
                    :spatial_support, :provenance, :recorded_seq
                )
                """,
                payload,
            )
            return True
        except sqlite3.IntegrityError:
            self._seq -= 1
            return False

    def bulk_observations(self, rows: list[dict]) -> int:
        payload = []
        for row in rows:
            item = dict(row)
            item["recorded_seq"] = self._next_seq()
            payload.append(item)
        self._conn.executemany(
            """
            INSERT INTO observations (
                phase, source, variable, obs_time, value, unit,
                spatial_support, provenance, recorded_seq
            ) VALUES (
                :phase, :source, :variable, :obs_time, :value, :unit,
                :spatial_support, :provenance, :recorded_seq
            )
            """,
            payload,
        )
        return len(payload)

    def insert_prediction(self, row: dict) -> int:
        payload = dict(row)
        payload["recorded_seq"] = self._next_seq()
        cur = self._conn.execute(
            """
            INSERT INTO predictions (
                phase, issued_time, target_time, horizon_days, target_variable,
                raw_value, model_version, feature_time, recorded_seq
            ) VALUES (
                :phase, :issued_time, :target_time, :horizon_days, :target_variable,
                :raw_value, :model_version, :feature_time, :recorded_seq
            )
            """,
            payload,
        )
        return int(cur.lastrowid)

    def insert_correction(self, row: dict) -> None:
        self._conn.execute(
            """
            INSERT INTO corrections (
                prediction_id, season, bias_monsoon_before, bias_other_before,
                bias_monsoon_after, bias_other_after, corrected_value,
                half_life_days, cap, observation_present
            ) VALUES (
                :prediction_id, :season, :bias_monsoon_before, :bias_other_before,
                :bias_monsoon_after, :bias_other_after, :corrected_value,
                :half_life_days, :cap, :observation_present
            )
            """,
            row,
        )

    def update_correction(self, prediction_id: int, bias_after: dict, observation_present: bool) -> None:
        self._conn.execute(
            """
            UPDATE corrections
            SET bias_monsoon_after = ?, bias_other_after = ?, observation_present = ?
            WHERE prediction_id = ?
            """,
            (
                bias_after["monsoon"],
                bias_after["other"],
                1 if observation_present else 0,
                prediction_id,
            ),
        )

    def insert_residual(self, row: dict) -> None:
        self._conn.execute(
            """
            INSERT INTO residuals (
                prediction_id, observed_value, residual_raw, residual_corrected,
                abs_raw, abs_corrected
            ) VALUES (
                :prediction_id, :observed_value, :residual_raw, :residual_corrected,
                :abs_raw, :abs_corrected
            )
            """,
            row,
        )

    def insert_state(self, row: dict) -> None:
        payload = dict(row)
        payload["recorded_seq"] = self._next_seq()
        self._conn.execute(
            """
            INSERT INTO digital_states (
                phase, state_time, kind, variable, value, unit, source,
                model_version, note, recorded_seq
            ) VALUES (
                :phase, :state_time, :kind, :variable, :value, :unit, :source,
                :model_version, :note, :recorded_seq
            )
            """,
            payload,
        )

    def insert_scene(self, row: dict) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO satellite_scenes (
                scene_id, acquired_time, orbit_pass, vv_mean_db, vh_mean_db,
                water_fraction, inundated_km2, permanent_water_fraction,
                slope_mask_max_deg, vv_drop_db, provenance
            ) VALUES (
                :scene_id, :acquired_time, :orbit_pass, :vv_mean_db, :vh_mean_db,
                :water_fraction, :inundated_km2, :permanent_water_fraction,
                :slope_mask_max_deg, :vv_drop_db, :provenance
            )
            """,
            row,
        )

    def insert_log(self, phase: str, step_date: str, action: str, detail: str = "") -> None:
        self._conn.execute(
            """
            INSERT INTO replay_log (phase, step_date, action, detail, recorded_seq)
            VALUES (?, ?, ?, ?, ?)
            """,
            (phase, step_date, action, detail, self._next_seq()),
        )

    def set_status(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            INSERT INTO system_status (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, utc_now()),
        )

    def status_map(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM system_status").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def max_observation_time(self, variable: str) -> str | None:
        row = self._conn.execute(
            "SELECT MAX(obs_time) AS t FROM observations WHERE variable = ?",
            (variable,),
        ).fetchone()
        return None if row["t"] is None else str(row["t"])

    def count(self, table: str) -> int:
        allowed = {
            "observations",
            "predictions",
            "residuals",
            "corrections",
            "digital_states",
            "satellite_scenes",
            "replay_log",
        }
        if table not in allowed:
            raise ValueError(f"Unknown table {table}")
        return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def prediction_before_observation(self, target_time: str, horizon: int = 1) -> bool:
        pred = self._conn.execute(
            """
            SELECT recorded_seq FROM predictions
            WHERE target_time = ? AND horizon_days = ? AND phase = 'replay'
            """,
            (target_time, horizon),
        ).fetchone()
        obs = self._conn.execute(
            """
            SELECT recorded_seq FROM observations
            WHERE variable = 'discharge' AND obs_time = ? AND phase = 'replay'
            """,
            (target_time,),
        ).fetchone()
        if pred is None or obs is None:
            return False
        return int(pred["recorded_seq"]) < int(obs["recorded_seq"])

    def latest_states(self, phase: str = "replay") -> list[sqlite3.Row]:
        return self._conn.execute(
            """
            SELECT state_time, kind, variable, value, unit, source, model_version, note
            FROM digital_states
            WHERE phase = ?
              AND id IN (
                  SELECT MAX(id) FROM digital_states
                  WHERE phase = ?
                  GROUP BY kind, variable
              )
            ORDER BY kind, variable
            """,
            (phase, phase),
        ).fetchall()


def attributes_json(payload: dict) -> str:
    return json.dumps(payload, default=str)
