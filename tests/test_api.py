import pytest
from fastapi.testclient import TestClient

from src import api

VALID = {
    "description": "Phase 2 randomized trial of a GLP-1 agonist for type 2 diabetes in adults",
    "phase": "PHASE2",
    "sponsor_class": "industry",
    "intervention_types": ["drug"],
}


@pytest.fixture()
def client(bundle, retrieval):
    api.STATE.clear()
    api.STATE.update(model=bundle, retrieval=retrieval)
    with TestClient(api.app) as c:
        yield c
    api.STATE.clear()


@pytest.fixture()
def bare_client(monkeypatch, tmp_path):
    """No artifacts on disk: the service must still start and say why it isn't ready."""
    api.STATE.clear()
    monkeypatch.setattr(api, "ARTIFACTS_DIR", tmp_path)
    with TestClient(api.app) as c:
        yield c
    api.STATE.clear()


def test_health(client):
    assert client.get("/").json()["status"] == "ok"


def test_ready(client):
    body = client.get("/ready").json()
    assert body["status"] == "ready" and body["trials_indexed"] > 0


def test_analyze_shape(client):
    body = client.post("/analyze", json=VALID).json()
    assert 0 <= body["completion_probability"] <= 1
    assert body["risk"] in {"low", "medium", "high"}
    assert len(body["similar_trials"]) == 5
    assert body["similar_trials"][0]["url"].startswith("https://clinicaltrials.gov/study/NCT")
    assert 0 <= body["historical_completion_rate_of_similar"] <= 1


def test_top_factors_name_input_fields(client):
    factors = client.post("/analyze", json=VALID).json()["top_factors"]
    assert 1 <= len(factors) <= 4
    allowed = set(api.Trial.model_fields) | {f"type_{t.lower()}" for t in api.INTERVENTION_TYPES}
    for f in factors:
        assert f["feature"] in allowed
        assert f["effect"] == ("raises" if f["log_odds"] > 0 else "lowers")


def test_top_terms_come_from_description(client):
    desc = "pilot feasibility study of a new drug"
    terms = client.post("/analyze", json=dict(VALID, description=desc)).json()["top_terms"]
    assert terms and all(t["term"] in desc for t in terms)
    assert all(t["effect"] == ("raises" if t["weight"] > 0 else "lowers") for t in terms)


def test_sponsor_signal_is_learned(client):
    industry = client.post("/analyze", json=VALID).json()["completion_probability"]
    other = client.post("/analyze", json=dict(VALID, sponsor_class="OTHER")).json()["completion_probability"]
    assert industry > other


def test_k(client):
    assert len(client.post("/analyze?k=3", json=VALID).json()["similar_trials"]) == 3
    assert client.post("/analyze?k=0", json=VALID).status_code == 422
    assert client.post("/analyze?k=999", json=VALID).status_code == 422


@pytest.mark.parametrize("bad", [
    {"description": "too short"},
    {"phase": "PHASE9"},
    {"number_of_arms": 0},
    {"intervention_types": ["MAGIC"]},
])
def test_validation(client, bad):
    assert client.post("/analyze", json=dict(VALID, **bad)).status_code == 422


def test_model_endpoint(client):
    assert "results" in client.get("/model").json()


def test_runs_without_artifacts(bare_client):
    assert bare_client.get("/").status_code == 200
    assert bare_client.get("/ready").status_code == 503
    assert bare_client.post("/analyze", json=VALID).status_code == 503
