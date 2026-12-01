"""Smoke tests for the Starlette engagement API."""

from __future__ import annotations

from starlette.testclient import TestClient

from api.server import app


def test_health_and_options():
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True
    o = client.get("/api/options")
    assert o.status_code == 200
    body = o.json()
    assert "cv" in [p["id"] for p in body["predictors"]]
    assert "imm_ekf" in [p["id"] for p in body["predictors"]]


def test_episode_cv():
    client = TestClient(app)
    r = client.post(
        "/api/episode",
        json={
            "regime": "Cruise_Approach",
            "predictor": "cv",
            "guidance": "predictive_lead",
            "radar": "Clean",
            "kill_radius_m": 3.5,
            "seed": 0,
            "force": True,
        },
    )
    assert r.status_code == 200, r.text
    ep = r.json()
    assert ep["n_frames"] > 5
    assert len(ep["interceptor"]) == ep["n_frames"]
    assert ep["meta"]["predictor"] == "cv"
