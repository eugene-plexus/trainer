"""Tests for the trainer domain routes (v0.3 skeleton).

Run-control endpoints return 501 (engine not implemented); the
engine-independent endpoints (runs list, hardware, estimate) return real
responses.
"""

from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient


def test_list_runs_returns_empty(client: TestClient) -> None:
    response = client.get("/v1/trainer/runs")
    assert response.status_code == 200
    assert response.json() == {"runs": []}


def test_start_run_returns_501(client: TestClient) -> None:
    request_body = {
        "architecture": {
            "modelType": "decoder_only",
            "nLayer": 12,
            "nHead": 12,
            "nEmbd": 768,
            "blockSize": 1024,
            "vocabSize": 50257,
        },
        "recipe": {"kind": "pretraining"},
        "hyperparameters": {},
        "hardware": {"mode": "single_gpu"},
        "tokenizer": {"tokenizerId": str(uuid4())},
        "datasets": [{"datasetId": str(uuid4())}],
    }
    response = client.post("/v1/trainer/runs", json=request_body)
    assert response.status_code == 501
    body = response.json()
    assert body["component"] == "trainer"
    assert "not implemented" in body["detail"].lower()


def test_get_run_returns_501(client: TestClient) -> None:
    response = client.get(f"/v1/trainer/runs/{uuid4()}")
    assert response.status_code == 501


def test_run_lifecycle_actions_return_501(client: TestClient) -> None:
    run_id = uuid4()
    for action in ("pause", "resume", "cancel"):
        response = client.post(f"/v1/trainer/runs/{run_id}/{action}")
        assert response.status_code == 501, action


def test_run_events_and_metrics_return_501(client: TestClient) -> None:
    run_id = uuid4()
    assert client.get(f"/v1/trainer/runs/{run_id}/events").status_code == 501
    assert client.get(f"/v1/trainer/runs/{run_id}/metrics").status_code == 501


def test_checkpoint_endpoints_return_501(client: TestClient) -> None:
    run_id = uuid4()
    checkpoint_id = uuid4()
    assert client.get(f"/v1/trainer/runs/{run_id}/checkpoints").status_code == 501
    assert client.get(f"/v1/trainer/checkpoints/{checkpoint_id}").status_code == 501
    assert client.delete(f"/v1/trainer/checkpoints/{checkpoint_id}").status_code == 501


def test_hardware_returns_empty_inventory(client: TestClient) -> None:
    response = client.get("/v1/trainer/hardware")
    assert response.status_code == 200
    assert response.json() == {"devices": []}


def test_estimate_computes_param_count(client: TestClient) -> None:
    response = client.post(
        "/v1/trainer/estimate",
        json={
            "modelType": "decoder_only",
            "nLayer": 12,
            "nHead": 12,
            "nEmbd": 768,
            "blockSize": 1024,
            "vocabSize": 50257,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["paramCount"] > 0
    assert body["estimatedVramGb"] > 0
    assert body["chinchillaTokens"] == body["paramCount"] * 20


def test_estimate_rejects_indivisible_embedding(client: TestClient) -> None:
    response = client.post(
        "/v1/trainer/estimate",
        json={
            "modelType": "decoder_only",
            "nLayer": 12,
            "nHead": 10,  # 768 not divisible by 10
            "nEmbd": 768,
            "blockSize": 1024,
            "vocabSize": 50257,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert any("divisible" in e for e in body["validationErrors"])
