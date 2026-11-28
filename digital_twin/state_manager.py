"""Read the latest digital state back from the ledger."""

from __future__ import annotations

from storage.database import TwinDB


def current_state(db: TwinDB, phase: str = "replay") -> list[dict]:
    return [dict(row) for row in db.latest_states(phase)]


def system_status(db: TwinDB) -> dict[str, str]:
    return db.status_map()
