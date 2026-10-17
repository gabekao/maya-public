from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from maya.api import create_app
from maya.config import Settings
from maya.providers.deepseek_balance import DeepSeekBalanceClient


@pytest.mark.asyncio
async def test_deepseek_balance_client_normalizes_provider_response(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        return httpx.Response(
            200,
            json={
                "is_available": True,
                "balance_infos": [
                    {
                        "currency": "USD",
                        "total_balance": "12.3400",
                        "granted_balance": "2.3400",
                        "topped_up_balance": "10.0000",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek_balance.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    client = DeepSeekBalanceClient(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    result = await client.fetch()

    assert captured == {
        "url": "https://api.deepseek.com/user/balance",
        "authorization": "Bearer test-deepseek-key",
    }
    assert result["status"] == "available"
    assert result["isAvailable"] is True
    assert result["balances"] == [
        {
            "currency": "USD",
            "totalBalance": "12.3400",
            "grantedBalance": "2.3400",
            "toppedUpBalance": "10.0000",
        }
    ]
    assert result["fetchedAt"]
    assert result["error"] is None


@pytest.mark.asyncio
async def test_deepseek_balance_client_degrades_invalid_response(
    tmp_path,
    monkeypatch,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"is_available": True})
    )
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "maya.providers.deepseek_balance.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=transport),
    )
    client = DeepSeekBalanceClient(
        Settings(
            _env_file=None,
            state_dir=tmp_path / "state",
            deepseek_api_key="test-deepseek-key",
        )
    )

    result = await client.fetch()

    assert result["status"] == "unavailable"
    assert result["balances"] == []
    assert result["error"] == "DeepSeek returned an invalid balance response."


def test_deepseek_balance_api_reports_unconfigured(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/providers/deepseek/balance")

    assert response.status_code == 200
    assert response.json() == {
        "provider": "deepseek",
        "configured": False,
        "status": "unconfigured",
        "isAvailable": None,
        "balances": [],
        "fetchedAt": None,
        "error": None,
    }
