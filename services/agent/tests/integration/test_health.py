"""GET /health."""

import httpx
import pytest

from matrix_docs_agent.api import routes


async def test_health_reports_unreachable_ollama(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ollama": "unreachable"}


async def test_health_reports_ok_ollama(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_check(settings: object) -> bool:
        return True

    monkeypatch.setattr(routes, "check_ollama", fake_check)
    response = await client.get("/health")
    assert response.json() == {"status": "ok", "ollama": "ok"}
