"""Offline checks for the shared, single-operator deployment."""

from secrets import token_urlsafe

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import settings
from app.main import app
from frontend.api_client import API
from frontend.sse_client import APIError


def test_fail_closed(monkeypatch):
    monkeypatch.setattr(settings, "RENDER", True)
    monkeypatch.setattr(settings, "NEXUS_API_TOKEN", SecretStr(""))
    with pytest.raises(RuntimeError, match="NEXUS_API_TOKEN"), TestClient(app):
        pass


def test_protected_routes(monkeypatch):
    token = token_urlsafe(32)
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "NEXUS_API_TOKEN", SecretStr(token))
    with TestClient(app) as client:
        assert client.get("/health").is_success
        for method, path in [
            ("POST", "/research"), ("POST", "/research/stream"),
            ("POST", "/documents/upload"), ("GET", "/workspaces"),
            ("DELETE", "/workspaces/example"), ("GET", "/reports/example/pdf"),
            ("DELETE", "/research/cache"), ("GET", "/research/history")
        ]:
            assert client.request(method, path).status_code == 401
        client.headers["Authorization"] = "Bearer wrong"
        assert client.get("/workspaces").status_code == 401
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get("/workspaces").json() == []


def test_frontend_token_scope(monkeypatch):
    url = "https://example.org"
    monkeypatch.setattr("frontend.api_client.BACKEND", url)
    monkeypatch.setattr("frontend.api_client.REMOTE", True)
    token = token_urlsafe(32)
    with pytest.raises(APIError):
        API("https://other.example.org", token)

    def request(method, path, **kwargs):
        assert kwargs["headers"]["Authorization"] == f"Bearer {token}"
        return httpx.Response(200, content=b"%PDF-test")

    monkeypatch.setattr(httpx, "request", request)
    assert API(url, token).download("id", "pdf").startswith(b"%PDF-")
