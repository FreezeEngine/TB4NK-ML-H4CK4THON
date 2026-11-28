"""Focused tests for scoped operator protection of mutating /api endpoints.

Behaviour contract:
  * GET/HEAD stay anonymous (public dashboard).
  * POST/PUT/PATCH/DELETE under /api/ require the OPERATOR_API_TOKEN value in the
    X-Operator-Token header when that variable is configured.
  * With OPERATOR_API_TOKEN unset the previous anonymous behaviour is preserved.
"""

from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

from backend.main import (
    INVALID_TOKEN_DETAIL,
    MISSING_TOKEN_DETAIL,
    OPERATOR_TOKEN_ENV,
    OPERATOR_TOKEN_ENV_ALIASES,
    OPERATOR_TOKEN_HEADER,
    app,
    operator_token_from_env,
    tokens_equal,
)

TOKEN = "s3cret-operator-token"

MUTATING_CALLS = [
    (
        "/api/retrain",
        {"json": {"version_id": "no-such-version", "train_mode": "fast"}},
    ),
    (
        "/api/datasets/upload",
        {
            "files": {"file": ("categories.csv", b"category_id;slug\n1;food\n", "text/csv")},
            "data": {"file_type": "categories", "mode": "replace"},
        },
    ),
    ("/api/versions/v1_baseline/activate", {}),
]


@pytest.fixture()
def client() -> TestClient:
    # No context manager: skip lifespan, tests do not need registry seeding on startup.
    return TestClient(app)


@pytest.fixture()
def protected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPERATOR_TOKEN_ENV, TOKEN)


@pytest.fixture()
def unprotected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPERATOR_TOKEN_ENV, raising=False)


@pytest.mark.parametrize("path,kwargs", MUTATING_CALLS)
def test_mutating_routes_reject_missing_token(client: TestClient, protected, path, kwargs) -> None:
    res = client.post(path, **kwargs)
    assert res.status_code == 401
    assert res.json()["detail"] == MISSING_TOKEN_DETAIL
    assert res.headers["www-authenticate"].startswith("OperatorToken")
    assert res.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path,kwargs", MUTATING_CALLS)
def test_mutating_routes_reject_wrong_token(client: TestClient, protected, path, kwargs) -> None:
    res = client.post(path, headers={OPERATOR_TOKEN_HEADER: TOKEN + "x"}, **kwargs)
    assert res.status_code == 401
    assert res.json()["detail"] == INVALID_TOKEN_DETAIL


@pytest.mark.parametrize("path,kwargs", MUTATING_CALLS)
def test_mutating_routes_reject_empty_header(client: TestClient, protected, path, kwargs) -> None:
    res = client.post(path, headers={OPERATOR_TOKEN_HEADER: ""}, **kwargs)
    assert res.status_code == 401
    assert res.json()["detail"] == MISSING_TOKEN_DETAIL


def test_valid_token_reaches_handler(client: TestClient, protected) -> None:
    # Unknown version -> 404 from the handler: proves auth passed without publishing jobs.
    res = client.post(
        "/api/retrain",
        json={"version_id": "no-such-version", "train_mode": "fast"},
        headers={OPERATOR_TOKEN_HEADER: TOKEN},
    )
    assert res.status_code == 404
    assert "no-such-version" in res.json()["detail"]

    res = client.post(
        "/api/datasets/upload",
        files={"file": ("x.bin", b"nope", "application/octet-stream")},
        data={"file_type": "definitely-not-allowed"},
        headers={OPERATOR_TOKEN_HEADER: TOKEN},
    )
    assert res.status_code == 400
    assert "file_type" in res.json()["detail"]


def test_unset_env_keeps_anonymous_behaviour(client: TestClient, unprotected) -> None:
    res = client.post("/api/retrain", json={"version_id": "no-such-version", "train_mode": "fast"})
    assert res.status_code == 404

    res = client.post(
        "/api/datasets/upload",
        files={"file": ("x.bin", b"nope", "application/octet-stream")},
        data={"file_type": "definitely-not-allowed"},
    )
    assert res.status_code == 400


def test_read_endpoints_stay_anonymous(client: TestClient, protected) -> None:
    for path in ("/api/health", "/api/versions", "/api/jobs"):
        res = client.get(path)
        assert res.status_code == 200, path


def test_active_dashboard_is_public_and_not_cached(client: TestClient, protected) -> None:
    res = client.get("/api/dashboard")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    assert res.headers["content-type"].startswith("application/json")
    assert isinstance(res.json(), dict)


def test_token_env_is_stripped_but_header_is_exact(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPERATOR_TOKEN_ENV, f"  {TOKEN}\n")
    res = client.post(
        "/api/retrain",
        json={"version_id": "no-such-version", "train_mode": "fast"},
        headers={OPERATOR_TOKEN_HEADER: TOKEN},
    )
    assert res.status_code == 404

    res = client.post(
        "/api/retrain",
        json={"version_id": "no-such-version", "train_mode": "fast"},
        headers={OPERATOR_TOKEN_HEADER: f" {TOKEN}"},
    )
    assert res.status_code == 401


def test_tokens_equal_is_constant_time_safe_for_unicode() -> None:
    assert tokens_equal("пароль", "пароль") is True
    assert tokens_equal("пароль", "пароли") is False
    assert tokens_equal("", "token") is False


def test_alias_env_names_are_honoured() -> None:
    assert OPERATOR_TOKEN_ENV == "RETRAIN_OPERATOR_TOKEN"
    assert OPERATOR_TOKEN_ENV_ALIASES

    # Alias alone still enables protection (a renamed variable must not open the API).
    for name in (OPERATOR_TOKEN_ENV, *OPERATOR_TOKEN_ENV_ALIASES):
        os.environ.pop(name, None)
    try:
        os.environ[OPERATOR_TOKEN_ENV_ALIASES[0]] = TOKEN
        assert operator_token_from_env() == TOKEN
        os.environ[OPERATOR_TOKEN_ENV] = "canonical-wins"
        assert operator_token_from_env() == "canonical-wins"
    finally:
        for name in (OPERATOR_TOKEN_ENV, *OPERATOR_TOKEN_ENV_ALIASES):
            os.environ.pop(name, None)


def test_queue_failure_does_not_leak_amqp_credentials(
    client: TestClient, protected, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaked = "amqp://cashback:super-secret-pw@rabbitmq:5672/%2F"

    def boom(_payload: dict) -> None:
        raise RuntimeError(f"Connection refused: {leaked}")

    monkeypatch.setattr("backend.main._publish_retrain_task", boom)

    res = client.post(
        "/api/retrain",
        json={"version_id": "v1_baseline", "train_mode": "fast"},
        headers={OPERATOR_TOKEN_HEADER: TOKEN},
    )
    assert res.status_code == 503
    assert "super-secret-pw" not in json.dumps(res.json())
    assert "amqp://" not in res.json()["detail"]

    # /api/jobs is public, so stored job errors must be safe as well.
    jobs = client.get("/api/jobs").json()["jobs"]
    assert jobs
    assert "super-secret-pw" not in json.dumps(jobs)
    assert "rabbitmq:5672" not in json.dumps(jobs)
