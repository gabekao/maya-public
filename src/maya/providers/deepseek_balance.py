from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from maya.config import Settings
from maya.util import utc_now


class DeepSeekBalanceClient:
    """Reads account credit without exposing the provider API key to the browser."""

    def __init__(self, settings: Settings) -> None:
        self.api_key = settings.deepseek_api_key
        self.base_url = settings.deepseek_base_url.rstrip("/")

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    async def fetch(self) -> dict[str, Any]:
        if not self.configured:
            return self._result(status="unconfigured")

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=5.0)) as client:
                response = await client.get(
                    f"{self.base_url}/user/balance",
                    headers={
                        "Accept": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                    },
                )
        except httpx.TimeoutException:
            return self._result(
                status="unavailable",
                error="DeepSeek balance request timed out.",
            )
        except httpx.HTTPError:
            return self._result(
                status="unavailable",
                error="DeepSeek balance request failed.",
            )

        if response.status_code >= 400:
            return self._result(
                status="unavailable",
                error=f"DeepSeek balance request returned HTTP {response.status_code}.",
            )

        try:
            body = response.json()
            is_available, balances = _normalize_balance_response(body)
        except (TypeError, ValueError):
            return self._result(
                status="unavailable",
                error="DeepSeek returned an invalid balance response.",
            )

        return self._result(
            status="available",
            is_available=is_available,
            balances=balances,
        )

    def _result(
        self,
        *,
        status: str,
        is_available: bool | None = None,
        balances: list[dict[str, str]] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "provider": "deepseek",
            "configured": self.configured,
            "status": status,
            "isAvailable": is_available,
            "balances": balances or [],
            "fetchedAt": utc_now() if status != "unconfigured" else None,
            "error": error,
        }


def _normalize_balance_response(body: Any) -> tuple[bool, list[dict[str, str]]]:
    if not isinstance(body, dict) or not isinstance(body.get("is_available"), bool):
        raise ValueError("Missing DeepSeek balance availability.")
    raw_balances = body.get("balance_infos")
    if not isinstance(raw_balances, list):
        raise ValueError("Missing DeepSeek balance entries.")

    balances: list[dict[str, str]] = []
    for raw in raw_balances:
        if not isinstance(raw, dict):
            raise ValueError("Invalid DeepSeek balance entry.")
        currency = raw.get("currency")
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError("Invalid DeepSeek balance currency.")
        balances.append(
            {
                "currency": currency.strip().upper(),
                "totalBalance": _decimal_string(raw.get("total_balance")),
                "grantedBalance": _decimal_string(raw.get("granted_balance")),
                "toppedUpBalance": _decimal_string(raw.get("topped_up_balance")),
            }
        )
    return body["is_available"], balances


def _decimal_string(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid DeepSeek balance amount.")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid DeepSeek balance amount.") from error
    if not amount.is_finite():
        raise ValueError("Invalid DeepSeek balance amount.")
    return value
