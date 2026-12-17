"""Isolate backend tests from application data and external providers."""

import os
import socket

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from fastapi.testclient import TestClient

from app.config import settings
from app.storage.database import initialize_database


@pytest.fixture(autouse=True)
def isolated_backend(tmp_path, monkeypatch):
    from app.rag.vector_store import get_qdrant_client, initialize_collection

    monkeypatch.setattr(settings, "VISION_OPENROUTER_FALLBACK", False)
    connect = socket.socket.connect

    def offline(sock, address):
        # Windows asyncio builds its wakeup socket pair over loopback.
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect(sock, address)
        pytest.fail("Unexpected network connection in offline backend tests")

    monkeypatch.setattr(socket.socket, "connect", offline)
    for key in ("DOCUMENTS_DIR", "IMAGES_DIR", "TABLES_DIR", "REPORTS_DIR", "QDRANT_PATH"):
        monkeypatch.setattr(settings, key, tmp_path / key)
    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "nexus.db")
    monkeypatch.setattr(settings, "CHECKPOINT_DB_PATH", tmp_path / "checkpoints.db")
    settings.create_directories()
    initialize_database()
    yield
    if get_qdrant_client.cache_info().currsize:
        get_qdrant_client().close()
    get_qdrant_client.cache_clear()
    initialize_collection.cache_clear()


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
