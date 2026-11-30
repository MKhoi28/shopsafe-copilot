import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


def _client(monkeypatch, mock: bool) -> TestClient:
    monkeypatch.setenv("LOAD_MODELS", "false")           # unit tests never load the 1 GB models
    monkeypatch.setenv("LLM_PROVIDERS", "template")      # ...and never call a real LLM (no quota, no flakiness)
    monkeypatch.setenv("PREWARM_CACHE", "false")
    monkeypatch.setenv("MOCK_MODE", "true" if mock else "false")
    get_settings.cache_clear()
    return TestClient(create_app())


@pytest.fixture()
def client(monkeypatch):
    with _client(monkeypatch, mock=False) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture()
def mock_client(monkeypatch):
    with _client(monkeypatch, mock=True) as c:
        yield c
    get_settings.cache_clear()
