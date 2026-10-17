from __future__ import annotations

import json
import time
from typing import Any

from maya.config import Settings
from maya.context import ContextCompiler
from maya.db import Database
from maya.providers.deepseek import DeepSeekFastPathGateway
from maya.usage import UsageService
from maya.util import new_id, utc_now


class CognitionService:
    """Records explicit brain selection and keeps the old fast path isolated."""

    MINIMUM_ANSWER_CONFIDENCE = 0.78
    EVI_GATEWAY_ERROR_LIMIT = 2

    def __init__(
        self,
        settings: Settings,
        database: Database,
        context: ContextCompiler,
        gateway: DeepSeekFastPathGateway | None = None,
        usage: UsageService | None = None,
    ):
        self.settings = settings
        self.database = database
        self.context = context
        self.gateway = gateway or DeepSeekFastPathGateway(settings)
        self.usage = usage

    async def route_turn(
        self,
        *,
        session_id: str,
        user_turn_id: str,
        evi_call_id: str | None,
        compiled: dict[str, Any],
        voice_session_id: str | None = None,
        voice_call_id: str | None = None,
        allow_deepseek_fast_path: bool = False,
        selected_brain: str = "deepseek",
    ) -> dict[str, Any]:
        if selected_brain not in {"glm", "deepseek"}:
            raise ValueError("Selected conversation brain must be glm or deepseek")
        local_plan = compiled["turnPlan"]
        route_id = new_id("route")
        if self.settings.brain_mode == "mock":
            primary_provider = "mock"
            primary_model = "mock-maya"
        elif selected_brain == "deepseek":
            primary_provider = "deepseek"
            primary_model = self.settings.deepseek_model
        else:
            primary_provider = "z.ai"
            primary_model = self.settings.zai_model
        circuit_open = bool(
            selected_brain == "glm"
            and
            allow_deepseek_fast_path
            and (evi_call_id or voice_call_id)
            and self._voice_gateway_circuit_open(session_id)
        )
        should_gate = (
            selected_brain == "glm"
            and
            allow_deepseek_fast_path
            and self.gateway.configured
            and local_plan.get("routeHint") == "deepseek_candidate"
            and self.settings.brain_mode != "mock"
            and not circuit_open
        )
        bypass_error = (
            "DeepSeek routing paused for this voice session after repeated empty or "
            "invalid decisions; GLM fallback is active."
            if circuit_open
            else None
        )
        status = (
            "routing"
            if should_gate
            else "bypassed"
            if selected_brain == "deepseek" or self.gateway.configured
            else "disabled"
        )
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT id FROM turn_routes WHERE user_turn_id = ?",
                (user_turn_id,),
            ).fetchone()
            if existing:
                route_id = str(existing["id"])
                connection.execute(
                    """
                    UPDATE turn_routes
                    SET evi_call_id = ?, voice_session_id = ?, voice_call_id = ?,
                        response_mode = ?, local_plan_json = ?,
                        status = ?, gateway_provider = 'deepseek',
                        gateway_model = ?, gateway_decision_json = NULL,
                        gateway_latency_ms = NULL, gateway_error = ?,
                        selected_provider = ?, selected_model = ?,
                        response_tier = ?, thinking_type = ?,
                        reasoning_effort = ?, created_at = ?, completed_at = NULL
                    WHERE id = ?
                    """,
                    (
                        evi_call_id,
                        voice_session_id,
                        voice_call_id,
                        compiled["responseShape"]["mode"],
                        json.dumps(local_plan, ensure_ascii=False),
                        status,
                        self.gateway.model,
                        bypass_error,
                        None if should_gate else primary_provider,
                        None if should_gate else primary_model,
                        local_plan["responseTier"],
                        local_plan["thinkingType"],
                        local_plan.get("reasoningEffort"),
                        utc_now(),
                        route_id,
                    ),
                )
            else:
                connection.execute(
                """
                INSERT INTO turn_routes(
                    id, session_id, user_turn_id, evi_call_id,
                    voice_session_id, voice_call_id, response_mode,
                    local_plan_json, status, gateway_provider, gateway_model,
                    gateway_error, selected_provider, selected_model, response_tier,
                    thinking_type, reasoning_effort, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, 'deepseek',
                    ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    route_id,
                    session_id,
                    user_turn_id,
                    evi_call_id,
                    voice_session_id,
                    voice_call_id,
                    compiled["responseShape"]["mode"],
                    json.dumps(local_plan, ensure_ascii=False),
                    status,
                    self.gateway.model,
                    bypass_error,
                    None if should_gate else primary_provider,
                    None if should_gate else primary_model,
                    local_plan["responseTier"],
                    local_plan["thinkingType"],
                    local_plan.get("reasoningEffort"),
                    utc_now(),
                ),
            )
        if not should_gate:
            return self._primary_result(
                route_id=route_id,
                local_plan=local_plan,
                provider=primary_provider,
                model=primary_model,
                gateway_status=status,
                gateway_error=bypass_error,
                route_decision=(
                    "architect_selected_deepseek"
                    if selected_brain == "deepseek"
                    else "conversation_primary_direct"
                    if not allow_deepseek_fast_path
                    else None
                ),
            )

        self.context.log_disclosure(
            self.database,
            session_id=session_id,
            provider="deepseek",
            purpose="fast_path_answer_or_defer",
            identity_hash=compiled["identityHash"],
            memory_ids=compiled["memoryIds"],
            source_ids=compiled.get("sourceIds", []),
        )
        started = time.perf_counter()
        try:
            self.context.record_memory_treads(
                compiled,
                tread_kind="conversation",
                operation_id=route_id,
                session_id=session_id,
                provider="deepseek",
                purpose="fast_path_answer_or_defer",
            )
            decision = await self.gateway.route(
                messages=compiled["messages"],
                response_shape=compiled["responseShape"],
                turn_plan=local_plan,
            )
            latency_ms = round((time.perf_counter() - started) * 1000)
        except Exception as error:
            latency_ms = round((time.perf_counter() - started) * 1000)
            raw_usage = getattr(error, "usage", None)
            if self.usage is not None and isinstance(raw_usage, dict):
                self.usage.record_tokens(
                    session_id=session_id,
                    turn_id=user_turn_id,
                    operation_id=route_id,
                    provider="deepseek",
                    model=str(getattr(error, "model", None) or self.gateway.model),
                    purpose="fast_path_answer_or_defer",
                    provider_request_id=getattr(error, "provider_request_id", None),
                    raw_usage=raw_usage,
                )
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE turn_routes
                    SET status = 'error', gateway_latency_ms = ?, gateway_error = ?,
                        selected_provider = ?, selected_model = ?, completed_at = ?
                    WHERE id = ? AND (? IS NULL OR evi_call_id = ?)
                      AND (? IS NULL OR voice_call_id = ?)
                    """,
                    (
                        latency_ms,
                        str(error)[:2000],
                        primary_provider,
                        primary_model,
                        utc_now(),
                        route_id,
                        evi_call_id,
                        evi_call_id,
                        voice_call_id,
                        voice_call_id,
                    ),
                )
            return self._primary_result(
                route_id=route_id,
                local_plan=local_plan,
                provider=primary_provider,
                model=primary_model,
                gateway_status="error",
                gateway_latency_ms=latency_ms,
                gateway_error=str(error),
            )

        raw_usage = decision.get("providerUsage")
        if self.usage is not None and isinstance(raw_usage, dict):
            self.usage.record_tokens(
                session_id=session_id,
                turn_id=user_turn_id,
                operation_id=route_id,
                provider="deepseek",
                model=str(decision.get("providerModel") or self.gateway.model),
                purpose="fast_path_answer_or_defer",
                provider_request_id=decision.get("providerRequestId"),
                raw_usage=raw_usage,
            )

        deepseek_answers = (
            decision["route"] == "answer"
            and decision["confidence"] >= self.MINIMUM_ANSWER_CONFIDENCE
        )
        if deepseek_answers:
            provider = "deepseek"
            model = self.gateway.model
            effective_plan = {
                **local_plan,
                "cognitiveMode": "direct",
                "thinkingType": "disabled",
                "reasoningEffort": None,
                "selectedProvider": provider,
                "selectedModel": model,
                "routeDecision": "deepseek_answer",
            }
            answer = decision["answer"]
        else:
            provider = primary_provider
            model = primary_model
            effort = (
                decision["reasoningEffort"]
                if decision["route"] == "glm"
                else "high"
            )
            effective_plan = {
                **local_plan,
                "cognitiveMode": "deliberate" if effort == "max" else "adaptive",
                "thinkingType": "enabled",
                "reasoningEffort": effort,
                "selectedProvider": provider,
                "selectedModel": model,
                "routeDecision": (
                    "deepseek_deferred"
                    if decision["route"] == "glm"
                    else "deepseek_low_confidence"
                ),
                "reasons": [
                    *local_plan["reasons"],
                    *decision["reasonCodes"],
                ],
            }
            answer = None
        stored_decision = {
            key: value
            for key, value in decision.items()
            if key
            not in {"answer", "providerUsage", "providerRequestId", "providerModel"}
        }
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE turn_routes
                SET status = 'complete', gateway_decision_json = ?,
                    gateway_latency_ms = ?, selected_provider = ?,
                    selected_model = ?, thinking_type = ?, reasoning_effort = ?,
                    completed_at = ?
                WHERE id = ? AND (? IS NULL OR evi_call_id = ?)
                  AND (? IS NULL OR voice_call_id = ?)
                """,
                (
                    json.dumps(stored_decision, ensure_ascii=False),
                    latency_ms,
                    provider,
                    model,
                    effective_plan["thinkingType"],
                    effective_plan.get("reasoningEffort"),
                    utc_now(),
                    route_id,
                    evi_call_id,
                    evi_call_id,
                    voice_call_id,
                    voice_call_id,
                ),
            )
        return {
            "routeId": route_id,
            "authorProvider": provider,
            "authorModel": model,
            "answer": answer,
            "turnPlan": effective_plan,
            "gateway": {
                "status": "complete",
                "decision": stored_decision,
                "latencyMs": latency_ms,
                "error": None,
            },
        }

    def _primary_result(
        self,
        *,
        route_id: str,
        local_plan: dict[str, Any],
        provider: str,
        model: str,
        gateway_status: str,
        gateway_latency_ms: int | None = None,
        gateway_error: str | None = None,
        route_decision: str | None = None,
    ) -> dict[str, Any]:
        return {
            "routeId": route_id,
            "authorProvider": provider,
            "authorModel": model,
            "answer": None,
            "turnPlan": {
                **local_plan,
                "selectedProvider": provider,
                "selectedModel": model,
                "routeDecision": route_decision
                or (
                    "local_glm_required"
                    if local_plan.get("routeHint") == "glm_required"
                    else "gateway_unavailable"
                ),
            },
            "gateway": {
                "status": gateway_status,
                "decision": None,
                "latencyMs": gateway_latency_ms,
                "error": gateway_error,
            },
        }

    def _voice_gateway_circuit_open(self, session_id: str) -> bool:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT status
                FROM turn_routes
                WHERE session_id = ?
                  AND (evi_call_id IS NOT NULL OR voice_call_id IS NOT NULL)
                  AND status IN ('complete', 'error')
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, self.EVI_GATEWAY_ERROR_LIMIT),
            ).fetchall()
        return (
            len(rows) == self.EVI_GATEWAY_ERROR_LIMIT
            and all(row["status"] == "error" for row in rows)
        )

    def status(self) -> dict[str, Any]:
        with self.database.connect() as connection:
            counts = {
                str(row["status"]): int(row["count"])
                for row in connection.execute(
                    """
                    SELECT status, COUNT(*) AS count
                    FROM turn_routes
                    GROUP BY status
                    """
                ).fetchall()
            }
        return {
            "router": {
                "method": "local_turn_planner_glm_primary_v2",
                "livePathExtraModelCall": "none_for_conversation",
                "conversationPolicy": "primary_only",
                "modes": ["direct", "adaptive", "deliberate"],
            },
            "fastPath": {
                "provider": "deepseek",
                "model": self.gateway.model,
                "configured": self.gateway.configured,
                "requiresExplicitOptIn": True,
                "conversationEnabled": False,
                "canAuthorSpeech": True,
                "canMutateState": False,
                "receivesIdentity": True,
                "receivesMemory": True,
                "answerConfidenceThreshold": self.MINIMUM_ANSWER_CONFIDENCE,
                "timeoutSeconds": self.gateway.timeout_seconds,
                "counts": counts,
            },
        }
