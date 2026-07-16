"""
Tests for app.api — health and simulation status endpoints.

Uses starlette.testclient.TestClient for synchronous API testing.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from starlette.testclient import TestClient

from app.api.main import app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Provide a synchronous test client for the FastAPI app."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Tests — Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    """Test the /health endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_body(self, client):
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "Trustworthy Medical FL"
        assert "version" in data

    def test_health_returns_json(self, client):
        response = client.get("/health")
        assert response.headers["content-type"].startswith("application/json")


# ---------------------------------------------------------------------------
# Tests — Simulation status endpoint
# ---------------------------------------------------------------------------

class TestSimulationStatusEndpoint:
    """Test the /simulation/status endpoint."""

    def test_status_returns_200(self, client):
        mock_sim = MagicMock()
        mock_sim.get_status.return_value = {
            "initialised": False,
            "num_clients": 0,
            "rounds_completed": 0,
            "total_rounds": 3,
            "clients": [],
        }
        with patch("app.api.routes.simulation._get_or_create_sim", return_value=mock_sim):
            response = client.get("/simulation/status")
        assert response.status_code == 200

    def test_status_response_structure(self, client):
        mock_sim = MagicMock()
        mock_sim.get_status.return_value = {
            "initialised": False,
            "num_clients": 0,
            "rounds_completed": 0,
            "total_rounds": 3,
            "clients": [],
        }
        with patch("app.api.routes.simulation._get_or_create_sim", return_value=mock_sim):
            response = client.get("/simulation/status")
        data = response.json()
        assert "running" in data
        assert "initialised" in data
        assert "rounds_completed" in data
        assert "total_rounds" in data

    def test_status_running_is_boolean(self, client):
        mock_sim = MagicMock()
        mock_sim.get_status.return_value = {
            "initialised": False,
            "num_clients": 0,
            "rounds_completed": 0,
            "total_rounds": 5,
            "clients": [],
        }
        with patch("app.api.routes.simulation._get_or_create_sim", return_value=mock_sim):
            response = client.get("/simulation/status")
        data = response.json()
        assert isinstance(data["running"], bool)


# ---------------------------------------------------------------------------
# Tests — Docs endpoint (smoke test)
# ---------------------------------------------------------------------------

class TestDocsEndpoint:
    """Verify the OpenAPI docs are served."""

    def test_openapi_json(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "paths" in schema
        assert "/health" in schema["paths"]
