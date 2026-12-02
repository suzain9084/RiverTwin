"""HTTP API for the Gomlai flood twin replay."""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import ARTIFACTS

app = FastAPI(title="Gomlai flood digital twin")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load(name: str):
    path = ARTIFACTS / name
    if not path.exists():
        raise HTTPException(status_code=503, detail="Run python -m backend.pipeline before starting the API.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional(name: str):
    path = ARTIFACTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    ready = (ARTIFACTS / "summary.json").exists()
    return {"status": "ok" if ready else "needs_pipeline", "gauge": "7007 Gomlai"}


@app.get("/api/dashboard")
def dashboard():
    return {
        "summary": _load("summary.json"),
        "days": _load("replay.json"),
        "catchment": _load("catchment.geojson"),
        "flood": _load_optional("flood.geojson"),
    }
