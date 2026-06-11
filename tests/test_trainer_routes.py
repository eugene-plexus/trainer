"""Tests for the trainer domain routes against the live execution engine.

The engine runs in `inline` mode so a POST /runs trains synchronously and the 201
response already reflects the terminal state. Covers the full run lifecycle through
the HTTP surface plus error mappings; `estimate` stays engine-independent.
"""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from fastapi.testclient import TestClient

_TINY_ARCH = {
    "modelType": "decoder_only",
    "nLayer": 2,
    "nHead": 4,
    "nKvHead": 2,
    "nEmbd": 32,
    "blockSize": 16,
    "vocabSize": 64,
}


def _request(dataset_id: str) -> dict:
    return {
        "architecture": _TINY_ARCH,
        "recipe": {"kind": "pretraining"},
        "hyperparameters": {
            "batchSize": 8,
            "maxSteps": 12,
            "seed": 0,
            "optimizer": {"kind": "adamw", "learningRate": 1e-2},
        },
        "hardware": {"mode": "cpu"},
        "tokenizer": {"tokenizerId": str(uuid4()), "vocabSize": 64},
        "datasets": [{"datasetId": dataset_id}],
    }


def test_list_runs_starts_empty(client: TestClient) -> None:
    response = client.get("/v1/trainer/runs")
    assert response.status_code == 200
    assert response.json() == {"runs": []}


def test_full_run_lifecycle(inline_client: TestClient, make_dataset: Callable[..., str]) -> None:
    client = inline_client
    dataset_id = make_dataset()

    started = client.post("/v1/trainer/runs", json=_request(dataset_id))
    assert started.status_code == 201, started.text
    run = started.json()
    assert run["status"] == "completed"  # inline -> terminal already
    run_id = run["runId"]
    assert run["currentStep"] == 12
    assert run["checkpointCount"] >= 1

    # the run is fetchable + listed
    assert client.get(f"/v1/trainer/runs/{run_id}").json()["status"] == "completed"
    assert any(r["runId"] == run_id for r in client.get("/v1/trainer/runs").json()["runs"])

    # metrics streamed
    points = client.get(f"/v1/trainer/runs/{run_id}/metrics").json()["points"]
    assert len(points) >= 1
    assert points[0]["loss"] > 0

    # checkpoints exist + are individually fetchable + deletable
    cks = client.get(f"/v1/trainer/runs/{run_id}/checkpoints").json()["checkpoints"]
    assert len(cks) >= 1
    ckpt_id = cks[0]["checkpointId"]
    assert client.get(f"/v1/trainer/checkpoints/{ckpt_id}").status_code == 200
    assert client.delete(f"/v1/trainer/checkpoints/{ckpt_id}").status_code == 204
    assert client.get(f"/v1/trainer/checkpoints/{ckpt_id}").status_code == 404


def test_start_run_missing_dataset_400(client: TestClient) -> None:
    resp = client.post("/v1/trainer/runs", json=_request(str(uuid4())))
    assert resp.status_code == 400
    assert resp.json()["component"] == "trainer"


def test_start_run_unsupported_kind_400(
    inline_client: TestClient, make_dataset: Callable[..., str]
) -> None:
    body = _request(make_dataset())
    body["recipe"]["kind"] = "dpo"
    resp = inline_client.post("/v1/trainer/runs", json=body)
    assert resp.status_code == 400
    assert "dpo" in resp.json()["detail"]


def test_get_unknown_run_404(client: TestClient) -> None:
    assert client.get(f"/v1/trainer/runs/{uuid4()}").status_code == 404


def test_lifecycle_actions_on_unknown_run_404(client: TestClient) -> None:
    run_id = uuid4()
    for action in ("pause", "resume", "cancel"):
        assert client.post(f"/v1/trainer/runs/{run_id}/{action}").status_code == 404, action


def test_events_deferred_metrics_unknown_404(client: TestClient) -> None:
    run_id = uuid4()
    assert client.get(f"/v1/trainer/runs/{run_id}/events").status_code == 501
    assert client.get(f"/v1/trainer/runs/{run_id}/metrics").status_code == 404


def test_checkpoint_endpoints_unknown_404(client: TestClient) -> None:
    assert client.get(f"/v1/trainer/runs/{uuid4()}/checkpoints").status_code == 404
    assert client.get(f"/v1/trainer/checkpoints/{uuid4()}").status_code == 404
    assert client.delete(f"/v1/trainer/checkpoints/{uuid4()}").status_code == 404


def test_hardware_returns_empty_inventory_on_cpu(client: TestClient) -> None:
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
            "nHead": 10,
            "nEmbd": 768,
            "blockSize": 1024,
            "vocabSize": 50257,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert any("divisible" in e for e in body["validationErrors"])
