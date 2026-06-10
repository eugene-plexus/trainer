"""Tests for v0.2 bearer auth on the trainer component.

Same verify-only pattern as orchestrator and hemisphere-driver. Tests
mint JWTs directly with PyJWT against a known signing key (standing in
for the watchdog) and assert the dependency layer accepts/rejects the
right shapes.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Iterator
from pathlib import Path

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eugene_plexus_trainer.app import create_app
from eugene_plexus_trainer.auth_state import AuthState
from eugene_plexus_trainer.settings import Settings

_JWT_ALG = "HS256"


def _issue(
    *,
    signing_key: bytes,
    sub: str,
    aud: str,
    ttl_seconds: int = 60,
    iat: int | None = None,
) -> str:
    issued_at = iat if iat is not None else int(time.time())
    claims = {
        "sub": sub,
        "aud": aud,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
    }
    return jwt.encode(claims, signing_key, algorithm=_JWT_ALG)


@pytest.fixture
def signing_key() -> bytes:
    return secrets.token_bytes(32)


@pytest.fixture
def authed_app(tmp_path: Path, signing_key: bytes) -> FastAPI:
    settings = Settings(config_file=tmp_path / "config.yaml")
    app = create_app(settings=settings)
    app.state.auth_state = AuthState(
        signing_key=signing_key,
        service_token=_issue(
            signing_key=signing_key,
            sub="trainer",
            aud="service:trainer",
            ttl_seconds=365 * 24 * 3600,
        ),
        master_key=None,
    )
    return app


@pytest.fixture
def authed_client(authed_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(authed_app) as c:
        yield c


@pytest.fixture
def operator_token(signing_key: bytes) -> str:
    return _issue(signing_key=signing_key, sub="operator", aud="operator")


@pytest.fixture
def coordinator_service_token(signing_key: bytes) -> str:
    return _issue(signing_key=signing_key, sub="coordinator", aud="service:coordinator")


# --------------------------------------------------------------------------- #
# Auth-disabled (default fixtures) — unchanged behavior
# --------------------------------------------------------------------------- #


def test_auth_disabled_lets_everything_through(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200
    assert client.get("/v1/config").status_code == 200


# --------------------------------------------------------------------------- #
# Health always open
# --------------------------------------------------------------------------- #


def test_healthz_is_always_open(authed_client: TestClient) -> None:
    assert authed_client.get("/healthz").status_code == 200


# --------------------------------------------------------------------------- #
# Missing / wrong-key / expired tokens reject with Problem JSON
# --------------------------------------------------------------------------- #


def test_missing_bearer_rejects_with_401(authed_client: TestClient) -> None:
    response = authed_client.get("/v1/config")
    assert response.status_code == 401
    assert response.json()["detail"]["component"] == "trainer"


def test_wrong_signing_key_rejects(authed_client: TestClient) -> None:
    other = secrets.token_bytes(32)
    token = _issue(signing_key=other, sub="operator", aud="operator")
    response = authed_client.get("/v1/config", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_expired_token_rejects(authed_client: TestClient, signing_key: bytes) -> None:
    expired = _issue(
        signing_key=signing_key,
        sub="operator",
        aud="operator",
        ttl_seconds=-60,
        iat=int(time.time()) - 120,
    )
    response = authed_client.get("/v1/config", headers={"Authorization": f"Bearer {expired}"})
    assert response.status_code == 401


# --------------------------------------------------------------------------- #
# Operator audience accepted on operator routes + run-control routes
# --------------------------------------------------------------------------- #


def test_operator_token_accepted_on_config(authed_client: TestClient, operator_token: str) -> None:
    response = authed_client.get(
        "/v1/config", headers={"Authorization": f"Bearer {operator_token}"}
    )
    assert response.status_code == 200


def test_operator_token_accepted_on_runs(authed_client: TestClient, operator_token: str) -> None:
    response = authed_client.get(
        "/v1/trainer/runs", headers={"Authorization": f"Bearer {operator_token}"}
    )
    assert response.status_code == 200


# --------------------------------------------------------------------------- #
# Service audience rejected on config, accepted on run control
# --------------------------------------------------------------------------- #


def test_service_token_rejected_on_config_patch(
    authed_client: TestClient, coordinator_service_token: str
) -> None:
    """A compromised coordinator must not be able to rewrite the trainer's
    config (e.g. repoint the checkpoint directory)."""
    response = authed_client.patch(
        "/v1/config",
        json={"minGpuMemoryGb": 1},
        headers={"Authorization": f"Bearer {coordinator_service_token}"},
    )
    assert response.status_code == 401


def test_service_token_accepted_on_runs(
    authed_client: TestClient, coordinator_service_token: str
) -> None:
    """Normal production path: the coordinator lists/controls runs using
    its service:coordinator token."""
    response = authed_client.get(
        "/v1/trainer/runs",
        headers={"Authorization": f"Bearer {coordinator_service_token}"},
    )
    assert response.status_code == 200


# --------------------------------------------------------------------------- #
# load_auth_state contract
# --------------------------------------------------------------------------- #


def test_load_auth_state_disabled_when_no_signing_key() -> None:
    from eugene_plexus_trainer.auth_state import load_auth_state

    state = load_auth_state(signing_key_b64=None, service_token=None, master_key_b64=None)
    assert state.auth_disabled is True


def test_load_auth_state_rejects_partial_auth() -> None:
    from eugene_plexus_trainer.auth_state import load_auth_state

    with pytest.raises(ValueError, match="inconsistent"):
        load_auth_state(
            signing_key_b64=None,
            service_token="dummy",
            master_key_b64=None,
        )


def test_load_auth_state_rejects_wrong_length_signing_key() -> None:
    import base64

    from eugene_plexus_trainer.auth_state import load_auth_state

    short = base64.b64encode(b"\x00" * 16).decode("ascii")
    with pytest.raises(ValueError, match="32 bytes"):
        load_auth_state(
            signing_key_b64=short,
            service_token=None,
            master_key_b64=None,
        )
