from __future__ import annotations

from decimal import Decimal
from typing import Any

from maya.db import Database
from maya.usage import DEEPSEEK_PRICING, MILLION
from maya.util import canonical_json, new_id, utc_now


class MaintenanceUsageRecorder:
    """Persist provider usage that is not necessarily owned by a conversation.

    The regular usage ledger requires a session. Rolling intake and Meditation
    can also run during recovery or global maintenance, so they use this
    parallel provenance ledger.
    """

    def __init__(self, database: Database):
        self.database = database

    def record(self, event: dict[str, Any]) -> str | None:
        raw_usage = (
            dict(event["rawUsage"])
            if isinstance(event.get("rawUsage"), dict)
            else {}
        )
        prompt_tokens = _integer(raw_usage.get("prompt_tokens"))
        cached_tokens = _integer(raw_usage.get("prompt_cache_hit_tokens"))
        misses = raw_usage.get("prompt_cache_miss_tokens")
        input_tokens = (
            _integer(misses)
            if misses is not None
            else max(0, prompt_tokens - cached_tokens)
        )
        output_tokens = _integer(raw_usage.get("completion_tokens"))
        provider = str(event.get("provider") or "deepseek").strip().lower()
        model = str(event.get("model") or "")
        cost: Decimal | None = None
        if provider == "deepseek" and model.lower() == "deepseek-v4-flash":
            cost = (
                Decimal(input_tokens) * Decimal(DEEPSEEK_PRICING["input"])
                + Decimal(cached_tokens)
                * Decimal(DEEPSEEK_PRICING["cachedInput"])
                + Decimal(output_tokens) * Decimal(DEEPSEEK_PRICING["output"])
            ) / MILLION

        event_id = new_id("maintenance-usage")
        request_id = (
            str(event["requestId"]) if event.get("requestId") is not None else None
        )
        with self.database.transaction() as connection:
            inserted = connection.execute(
                """
                INSERT OR IGNORE INTO maintenance_provider_usage(
                    id, session_id, intake_job_id, background_run_id,
                    operation_id, provider, model, purpose,
                    provider_request_id, input_tokens, cached_input_tokens,
                    output_tokens, characters, duration_ms, raw_usage_json,
                    cost_usd, accuracy, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    _optional_text(event.get("sessionId")),
                    _optional_text(event.get("intakeJobId")),
                    _optional_text(event.get("backgroundRunId")),
                    _optional_text(event.get("operationId")),
                    provider,
                    model,
                    str(event.get("purpose") or "memory_maintenance"),
                    request_id,
                    input_tokens,
                    cached_tokens,
                    output_tokens,
                    canonical_json(raw_usage),
                    _decimal_text(cost) if cost is not None else None,
                    "exact" if raw_usage else "unknown",
                    utc_now(),
                ),
            ).rowcount
        return event_id if inserted else None

    def summary(self, background_run_id: str | None = None) -> dict[str, Any]:
        """Return the latest/current Meditation spend and the retained lifetime total."""

        with self.database.connect() as connection:
            tracked_run_id = _optional_text(background_run_id)
            if tracked_run_id is None:
                latest = connection.execute(
                    """
                    SELECT background_run_id
                    FROM maintenance_provider_usage
                    WHERE background_run_id IS NOT NULL
                    ORDER BY created_at DESC, id DESC
                    LIMIT 1
                    """
                ).fetchone()
                tracked_run_id = (
                    str(latest["background_run_id"])
                    if latest is not None and latest["background_run_id"]
                    else None
                )
            rows = connection.execute(
                """
                SELECT background_run_id, provider, model, purpose,
                       input_tokens, cached_input_tokens, output_tokens,
                       characters, duration_ms, cost_usd, accuracy, created_at
                FROM maintenance_provider_usage
                ORDER BY created_at, id
                """
            ).fetchall()
        current_rows = [
            row
            for row in rows
            if tracked_run_id is not None
            and str(row["background_run_id"] or "") == tracked_run_id
        ]
        return {
            "currency": "USD",
            "basis": "provider_usage_at_recorded_list_rates",
            "trackedRunId": tracked_run_id,
            "currentRun": self._aggregate(current_rows),
            "lifetime": self._aggregate(rows),
            "updatedAt": (
                str(rows[-1]["created_at"]) if rows else None
            ),
        }

    @staticmethod
    def _aggregate(rows: list[Any]) -> dict[str, Any]:
        total = Decimal("0")
        has_unpriced = False
        providers: dict[str, dict[str, Any]] = {}
        purposes: dict[str, dict[str, Any]] = {}
        run_ids: set[str] = set()
        accuracies: set[str] = set()
        for row in rows:
            provider = str(row["provider"])
            purpose = str(row["purpose"])
            provider_item = providers.setdefault(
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
                },
            )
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
                },
            )
            if row["background_run_id"]:
                run_ids.add(str(row["background_run_id"]))
            accuracies.add(str(row["accuracy"]))
            provider_item["models"].add(str(row["model"]))
            provider_item["eventCount"] += 1
            provider_item["inputTokens"] += int(row["input_tokens"])
            provider_item["cachedInputTokens"] += int(row["cached_input_tokens"])
            provider_item["outputTokens"] += int(row["output_tokens"])
            purpose_item["callCount"] += 1
            purpose_item["inputTokens"] += int(row["input_tokens"])
            purpose_item["cachedInputTokens"] += int(row["cached_input_tokens"])
            purpose_item["outputTokens"] += int(row["output_tokens"])
            if row["cost_usd"] is None:
                has_unpriced = True
                provider_item["hasUnpricedUsage"] = True
                purpose_item["hasUnpricedUsage"] = True
            else:
                cost = Decimal(str(row["cost_usd"]))
                total += cost
                provider_item["cost"] += cost
                purpose_item["cost"] += cost
        return {
            "costUsd": _decimal_text(total),
            "hasUnpricedUsage": has_unpriced,
            "accuracy": _aggregate_accuracy(accuracies),
            "eventCount": len(rows),
            "backgroundRunIds": sorted(run_ids),
            "inputTokens": sum(int(row["input_tokens"]) for row in rows),
            "cachedInputTokens": sum(
                int(row["cached_input_tokens"]) for row in rows
            ),
            "outputTokens": sum(int(row["output_tokens"]) for row in rows),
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
                }
                for item in purposes.values()
            ],
        }


def _integer(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _decimal_text(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.00000001")), "f")


def _aggregate_accuracy(values: set[str]) -> str:
    normalized = {value for value in values if value}
    if not normalized:
        return "none"
    if len(normalized) == 1:
        return next(iter(normalized))
    return "mixed"
