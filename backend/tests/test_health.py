from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes.health import get_db_readiness
from app.core.config import Settings
from app.main import create_app


def test_health_returns_ok_and_generates_request_id(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")

    data = response.json()
    assert data == {
        "status": "ok",
        "app": "gdpr-rag-assistant",
        "version": "0.2.0",
        "privacy_mode": "local",
        "llm_provider": "mock",
        "embedding_provider": "mock",
        "pii_redaction_enabled": True,
    }


def test_health_echoes_incoming_request_id(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "req-12345"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-12345"


def test_ready_returns_200_when_db_and_pgvector_ok(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db_readiness] = lambda: (True, True, None)

    response = TestClient(app).get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": True,
        "pgvector": True,
        "privacy_mode": "local",
        "detail": None,
    }


def test_ready_returns_503_when_database_down(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db_readiness] = lambda: (False, False, "connection refused")

    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "database": False,
        "pgvector": False,
        "privacy_mode": "local",
        "detail": "connection refused",
    }


def test_ready_returns_503_when_pgvector_missing(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_db_readiness] = lambda: (True, False, "pgvector extension missing")

    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "database": True,
        "pgvector": False,
        "privacy_mode": "local",
        "detail": "pgvector extension missing",
    }
