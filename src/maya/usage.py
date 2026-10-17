from __future__ import annotations

from decimal import Decimal
from typing import Any

from maya.config import Settings
from maya.db import Database
from maya.util import canonical_json, new_id, utc_now

MILLION = Decimal("1000000")
THOUSAND = Decimal("1000")
MINUTE_MS = Decimal("60000")

DEEPSEEK_PRICING = {
    "effectiveAt": "2026-08-03",
    "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    "unit": "USD per 1M tokens",
    "input": "0.14",
    "cachedInput": "0.0028",
    "output": "0.28",
}

GLM_52_PRICING = {
    "effectiveAt": "2026-08-03",
    "source": "https://docs.z.ai/guides/overview/pricing",
    "unit": "USD per 1M tokens",
    "input": "1.40",
    "cachedInput": "0.26",
    "output": "4.40",
}

HUME_PRICING = {
    "free": {"octave-2": None, "octave-1": None, "evi-4-mini": None},
    "starter": {"octave-2": None, "octave-1": None, "evi-4-mini": "0.035"},
    "creator": {"octave-2": "0.075", "octave-1": "0.150", "evi-4-mini": "0.035"},
    "pro": {"octave-2": "0.060", "octave-1": "0.120", "evi-4-mini": "0.030"},
    "scale": {"octave-2": "0.050", "octave-1": "0.100", "evi-4-mini": "0.025"},
    "business": {"octave-2": "0.025", "octave-1": "0.050", "evi-4-mini": "0.020"},
}


class UsageService:
    """Persists provider usage with immutable price inputs and reports task totals."""

    def __init__(self, database: Database, settings: Settings):
        self.database = database
        configured_plan = str(
            getattr(settings, "hume_billing_plan", "") or ""
        ).strip().lower()
        self.hume_plan = configured_plan if configured_plan in HUME_PRICING else None

    def record_tokens(
        self,
        *,
        session_id: str,
        provider: str,
        model: str,
        purpose: str,
        raw_usage: dict[str, Any],
        operation_id: str | None = None,
        turn_id: str | None = None,
        provider_request_id: str | None = None,
        accuracy: str = "exact",
    ) -> str | None:
        normalized_provider = provider.strip().lower()
        prompt_tokens = _integer(raw_usage.get("prompt_tokens"))
        completion_tokens = _integer(raw_usage.get("completion_tokens"))
        cached_tokens = 0
        input_tokens = prompt_tokens
        pricing: dict[str, Any] | None = None

        if normalized_provider == "deepseek" and model.lower() == "deepseek-v4-flash":
            cached_tokens = _integer(raw_usage.get("prompt_cache_hit_tokens"))
            misses = raw_usage.get("prompt_cache_miss_tokens")
            input_tokens = (
                _integer(misses) if misses is not None else max(0, prompt_tokens - cached_tokens)
            )
            pricing = {**DEEPSEEK_PRICING, "priced": True}
        elif normalized_provider in {"z.ai", "zai", "glm"} and model.lower() == "glm-5.2":
            details = raw_usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached_tokens = _integer(details.get("cached_tokens"))
            input_tokens = max(0, prompt_tokens - cached_tokens)
            pricing = {**GLM_52_PRICING, "priced": True}

        cost: Decimal | None = None
        if pricing is not None:
            cost = (
                Decimal(input_tokens) * Decimal(pricing["input"])
                + Decimal(cached_tokens) * Decimal(pricing["cachedInput"])
                + Decimal(completion_tokens) * Decimal(pricing["output"])
            ) / MILLION
        else:
            pricing = {
                "effectiveAt": "2026-08-03",
                "priced": False,
                "reason": f"No configured rate for {provider}/{model}.",
            }

        return self._insert(
            session_id=session_id,
            turn_id=turn_id,
            operation_id=operation_id,
            provider=normalized_provider,
            model=model,
            purpose=purpose,
            provider_request_id=provider_request_id,
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=completion_tokens,
            raw_usage=raw_usage,
            pricing=pricing,
            cost=cost,
            accuracy=accuracy,
        )

    def record_hume_tts(
        self,
        *,
        session_id: str,
        turn_id: str,
        model: str,
        characters: int,
        operation_id: str,
    ) -> str | None:
        rate = HUME_PRICING.get(self.hume_plan or "", {}).get(model)
        pricing = self._hume_snapshot(
            model=model,
            rate=rate,
            unit="USD per 1K submitted characters",
        )
        cost = Decimal(max(0, characters)) * Decimal(rate) / THOUSAND if rate else None
        return self._insert(
            session_id=session_id,
            turn_id=turn_id,
            operation_id=operation_id,
            provider="hume",
            model=model,
            purpose="speech_synthesis",
            characters=max(0, characters),
            raw_usage={"submittedCharacters": max(0, characters)},
            pricing=pricing,
            cost=cost,
            accuracy="estimated",
        )

    def record_hume_evi(
        self,
        *,
        session_id: str,
        duration_ms: int,
        provider_request_id: str | None,
        operation_id: str | None = None,
    ) -> str | None:
        model = "evi-4-mini"
        rate = HUME_PRICING.get(self.hume_plan or "", {}).get(model)
        pricing = self._hume_snapshot(
            model=model,
            rate=rate,
            unit="USD per connected minute",
        )
        bounded_duration = max(0, duration_ms)
        cost = Decimal(bounded_duration) * Decimal(rate) / MINUTE_MS if rate else None
        return self._insert(
            session_id=session_id,
            operation_id=operation_id,
            provider="hume",
            model=model,
            purpose="evi_conversation",
            provider_request_id=provider_request_id,
            duration_ms=bounded_duration,
            raw_usage={"locallyObservedDurationMs": bounded_duration},
            pricing=pricing,
            cost=cost,
            accuracy="estimated",
        )

    def summary(self, session_id: str) -> dict[str, Any]:
        return self.summaries([session_id])[session_id]

    def summaries(self, session_ids: list[str]) -> dict[str, dict[str, Any]]:
        requested_ids = list(dict.fromkeys(session_ids))
        if not requested_ids:
            return {}
        with self.database.connect() as connection:
            parent_by_id = {
                str(row["id"]): (
                    str(row["continued_from_session_id"])
                    if row["continued_from_session_id"]
                    else None
                )
                for row in connection.execute(
                    "SELECT id, continued_from_session_id FROM sessions"
                ).fetchall()
            }
            lineage_by_id = {
                session_id: _lineage(session_id, parent_by_id) for session_id in requested_ids
            }
            relevant_ids = list(
                dict.fromkeys(
                    lineage_id for lineage in lineage_by_id.values() for lineage_id in lineage
                )
            )
            rows_by_session: dict[str, list[Any]] = {
                relevant_id: [] for relevant_id in relevant_ids
            }
            if relevant_ids:
                placeholders = ",".join("?" for _ in relevant_ids)
                rows = connection.execute(
                    f"""
                    SELECT session_id, provider, model, purpose, input_tokens,
                           cached_input_tokens, output_tokens, characters,
                           duration_ms, cost_usd, accuracy
                    FROM provider_usage_events
                    WHERE session_id IN ({placeholders})
                    ORDER BY created_at
                    """,
                    tuple(relevant_ids),
                ).fetchall()
                for row in rows:
                    rows_by_session[str(row["session_id"])].append(row)
        return {
            session_id: {
                "currency": "USD",
                "basis": "provider_usage_at_recorded_list_rates",
                "humePlan": self.hume_plan,
                "direct": self._aggregate_rows(
                    rows_by_session.get(session_id, []),
                    [session_id],
                ),
                "lineage": self._aggregate_rows(
                    [
                        row
                        for lineage_id in lineage_by_id[session_id]
                        for row in rows_by_session.get(lineage_id, [])
                    ],
                    lineage_by_id[session_id],
                ),
            }
            for session_id in requested_ids
        }

    def _hume_snapshot(
        self,
        *,
        model: str,
        rate: str | None,
        unit: str,
    ) -> dict[str, Any]:
        if not rate:
            return {
                "effectiveAt": "2026-08-03",
                "source": "https://www.hume.ai/pricing",
                "priced": False,
                "billingPlan": self.hume_plan,
                "reason": (
                    "MAYA_HUME_BILLING_PLAN is not a supported metered plan."
                    if self.hume_plan is None
                    else f"No configured rate for Hume {model}."
                ),
            }
        return {
            "effectiveAt": "2026-08-03",
            "source": "https://www.hume.ai/pricing",
            "priced": True,
            "billingPlan": self.hume_plan,
            "model": model,
            "unit": unit,
            "rate": rate,
            "basis": "usage_value_estimate_not_monthly_invoice_allocation",
        }

    def _insert(
        self,
        *,
        session_id: str,
        provider: str,
        model: str,
        purpose: str,
        raw_usage: dict[str, Any],
        pricing: dict[str, Any],
        cost: Decimal | None,
        accuracy: str,
        turn_id: str | None = None,
        operation_id: str | None = None,
        provider_request_id: str | None = None,
        input_tokens: int = 0,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
        characters: int = 0,
        duration_ms: int = 0,
    ) -> str | None:
        event_id = new_id("usage")
        with self.database.transaction() as connection:
            inserted = connection.execute(
                """
                INSERT OR IGNORE INTO provider_usage_events(
                    id, session_id, turn_id, operation_id, provider, model,
                    purpose, provider_request_id, input_tokens,
                    cached_input_tokens, output_tokens, characters, duration_ms,
                    raw_usage_json, pricing_snapshot_json, cost_usd, accuracy,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    turn_id,
                    operation_id,
                    provider,
                    model,
                    purpose,
                    provider_request_id,
                    max(0, input_tokens),
                    max(0, cached_input_tokens),
                    max(0, output_tokens),
                    max(0, characters),
                    max(0, duration_ms),
                    canonical_json(raw_usage),
                    canonical_json(pricing),
                    _decimal_text(cost) if cost is not None else None,
                    accuracy,
                    utc_now(),
                ),
            ).rowcount
        return event_id if inserted else None

    def _aggregate_rows(
        self,
        rows: list[Any],
        session_ids: list[str],
    ) -> dict[str, Any]:
        total = Decimal("0")
        has_unpriced = False
        accuracies: set[str] = set()
        providers: dict[str, dict[str, Any]] = {}
        purposes: dict[str, dict[str, Any]] = {}
        for row in rows:
            provider = str(row["provider"])
            item = providers.setdefault(
                provider,
                {
                    "provider": provider,
                    "models": set(),
                    "cost": Decimal("0"),
                    "hasUnpricedUsage": False,
                    "eventCount": 0,
                    "inputTokens": 0,
                    "cachedInputTokens": 0,
                    "outputTokens": 0,
                    "characters": 0,
                    "durationMs": 0,
                },
            )
            purpose = str(row["purpose"])
            purpose_item = purposes.setdefault(
                purpose,
                {
                    "purpose": purpose,
                    "cost": Decimal("0"),
                    "hasUnpricedUsage": False,
                    "callCount": 0,
                    "inputTokens": 0,
                    "cachedInputTokens": 0,
                    "outputTokens": 0,
                    "characters": 0,
                    "durationMs": 0,
                },
            )
            item["models"].add(str(row["model"]))
            item["eventCount"] += 1
            item["inputTokens"] += int(row["input_tokens"])
            item["cachedInputTokens"] += int(row["cached_input_tokens"])
            item["outputTokens"] += int(row["output_tokens"])
            item["characters"] += int(row["characters"])
            item["durationMs"] += int(row["duration_ms"])
            purpose_item["callCount"] += 1
            purpose_item["inputTokens"] += int(row["input_tokens"])
            purpose_item["cachedInputTokens"] += int(row["cached_input_tokens"])
            purpose_item["outputTokens"] += int(row["output_tokens"])
            purpose_item["characters"] += int(row["characters"])
            purpose_item["durationMs"] += int(row["duration_ms"])
            accuracies.add(str(row["accuracy"]))
            if row["cost_usd"] is None:
                has_unpriced = True
                item["hasUnpricedUsage"] = True
                purpose_item["hasUnpricedUsage"] = True
            else:
                event_cost = Decimal(str(row["cost_usd"]))
                total += event_cost
                item["cost"] += event_cost
                purpose_item["cost"] += event_cost
        return {
            "costUsd": _decimal_text(total),
            "hasUnpricedUsage": has_unpriced,
            "accuracy": _aggregate_accuracy(accuracies),
            "eventCount": len(rows),
            "sessionIds": session_ids,
            "providers": [
                {
                    "provider": item["provider"],
                    "models": sorted(item["models"]),
                    "costUsd": _decimal_text(item["cost"]),
                    "hasUnpricedUsage": item["hasUnpricedUsage"],
                    "eventCount": item["eventCount"],
                    "inputTokens": item["inputTokens"],
                    "cachedInputTokens": item["cachedInputTokens"],
                    "outputTokens": item["outputTokens"],
                    "characters": item["characters"],
                    "durationSeconds": round(item["durationMs"] / 1000, 3),
                }
                for item in providers.values()
            ],
            "purposes": [
                {
                    "purpose": item["purpose"],
                    "callCount": item["callCount"],
                    "eventCount": item["callCount"],
                    "costUsd": _decimal_text(item["cost"]),
                    "hasUnpricedUsage": item["hasUnpricedUsage"],
                    "inputTokens": item["inputTokens"],
                    "cachedInputTokens": item["cachedInputTokens"],
                    "outputTokens": item["outputTokens"],
                    "characters": item["characters"],
                    "durationSeconds": round(item["durationMs"] / 1000, 3),
                }
                for item in purposes.values()
            ],
        }


def _lineage(
    session_id: str,
    parent_by_id: dict[str, str | None],
) -> list[str]:
    lineage: list[str] = []
    seen: set[str] = set()
    current: str | None = session_id
    while current and current not in seen:
        seen.add(current)
        lineage.append(current)
        current = parent_by_id.get(current)
    return lineage


def _integer(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _aggregate_accuracy(accuracies: set[str]) -> str:
    if not accuracies:
        return "none"
    if len(accuracies) == 1:
        return next(iter(accuracies))
    return "mixed"
