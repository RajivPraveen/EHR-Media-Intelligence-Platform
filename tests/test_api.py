"""Task 4/5 API tests via FastAPI TestClient (offline embedder)."""
import os

import pytest

# Force the deterministic offline embedder before the app starts its pipeline.
os.environ["EHR_PREFER_TRANSFORMER"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan -> runs the pipeline once
        yield c


def test_get_search_with_query_params(client):
    r = client.get("/search", params={"query": "pulmonary embolism", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    assert len(body["results"]) <= 3


def test_validation_endpoint(client):
    r = client.get("/validation")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["bundles_ok"] > 0
    assert body["bundles_failed"] == 0
    assert "report_text" in body


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["patients"] > 0


def test_search_endpoint_returns_ranked_results(client):
    r = client.post("/search", json={"query": "suspicious lung nodule", "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    assert len(body["results"]) <= 5
    scores = [hit["score"] for hit in body["results"]]
    assert scores == sorted(scores, reverse=True)  # ranked descending


def test_search_resource_type_filter(client):
    r = client.post(
        "/search",
        json={"query": "laboratory results", "resource_types": ["DiagnosticReport"], "top_k": 5},
    )
    assert r.status_code == 200
    assert all(h["resource_type"] == "DiagnosticReport" for h in r.json()["results"])


def test_search_rejects_bad_resource_type(client):
    r = client.post("/search", json={"query": "x", "resource_types": ["Bogus"]})
    assert r.status_code == 400


def test_patient_detail_has_summary_and_resources(client):
    pid = client.get("/patients").json()["patients"][0]["patient_id"]
    r = client.get(f"/patients/{pid}")
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["disclaimer"]
    assert isinstance(body["linked_resources"], list)
    assert body["audit_log"] is not None


def test_patient_bundle_is_fhir(client):
    pid = client.get("/patients").json()["patients"][0]["patient_id"]
    r = client.get(f"/patients/{pid}/bundle")
    assert r.status_code == 200
    assert r.json()["resourceType"] == "Bundle"


def test_missing_patient_404(client):
    assert client.get("/patients/NOPE").status_code == 404
