from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Any

from maya.action_integrity import ActionOutcome, classify_action_outcome
from maya.app_settings import AppSettingsService
from maya.config import Settings
from maya.contracts import ToolDefinition, ToolInputError
from maya.db import Database
from maya.history import HistoricalArchive
from maya.identity import IdentityService
from maya.main_prompt import MainPromptService
from maya.memory import MemoryService
from maya.revisions import RevisionCoordinator
from maya.sessions import SessionService
from maya.util import new_id, utc_now

ToolHandler = Callable[["ToolContext", dict[str, Any]], Any | Awaitable[Any]]


@dataclass(slots=True)
class ToolContext:
    session_id: str
    provider_call_id: str
    provider_name: str | None = None
    generation_job_id: str | None = None
    evi_call_id: str | None = None
    voice_session_id: str | None = None
    voice_call_id: str | None = None
    user_turn_id: str | None = None


@dataclass(slots=True)
class RegisteredTool:
    definition: ToolDefinition
    handler: ToolHandler
    allowed_providers: frozenset[str] | None = None


class ToolRegistry:
    def __init__(
        self,
        database: Database,
        *,
        on_action_receipt: Callable[[str], Any] | None = None,
    ):
        self.database = database
        self.on_action_receipt = on_action_receipt
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        definition: ToolDefinition,
        handler: ToolHandler,
        *,
        allowed_providers: Collection[str] | None = None,
    ) -> None:
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        normalized_providers = (
            frozenset(
                str(provider).strip().lower()
                for provider in allowed_providers
                if str(provider).strip()
            )
            if allowed_providers is not None
            else None
        )
        self._tools[definition.name] = RegisteredTool(
            definition,
            handler,
            normalized_providers,
        )

    @staticmethod
    def _provider_is_allowed(
        registered: RegisteredTool,
        provider_name: str | None,
    ) -> bool:
        # An unspecified provider is an internal/control-plane caller. Every
        # conversational AgentRunner supplies its provider name.
        if provider_name is None or registered.allowed_providers is None:
            return True
        return provider_name.strip().lower() in registered.allowed_providers

    def enabled(self, *, provider_name: str | None = None) -> list[ToolDefinition]:
        return [
            tool.definition
            for tool in self._tools.values()
            if tool.definition.enabled
            and self._provider_is_allowed(tool, provider_name)
        ]

    def all(self) -> list[ToolDefinition]:
        return [tool.definition for tool in self._tools.values()]

    def provider_definitions(
        self,
        *,
        provider_name: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": definition.name,
                    "description": definition.description,
                    "parameters": definition.input_schema,
                },
            }
            for definition in self.enabled(provider_name=provider_name)
        ]

    async def execute(
        self,
        *,
        session_id: str,
        provider_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        provider_name: str | None = None,
        generation_job_id: str | None = None,
        evi_call_id: str | None = None,
        voice_session_id: str | None = None,
        voice_call_id: str | None = None,
        user_turn_id: str | None = None,
    ) -> dict[str, Any]:
        registered = self._tools.get(tool_name)
        if registered is None or not registered.definition.enabled:
            raise ValueError(f"Unknown or disabled Maya tool: {tool_name}")
        if not self._provider_is_allowed(registered, provider_name):
            message = (
                f"{tool_name} is not authorized for the "
                f"{provider_name or 'unknown'} conversation provider"
            )
            return {
                "ok": False,
                "error": message,
                "errorDetails": {
                    "code": "provider_tool_not_authorized",
                    "message": message,
                    "retryable": False,
                },
            }
        invocation_id = new_id("tool")
        now = utc_now()
        arguments_json = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
        resolved_voice_session_id = voice_session_id
        resolved_voice_call_id = voice_call_id
        with self.database.transaction() as connection:
            if generation_job_id is not None and (
                resolved_voice_session_id is None
                or resolved_voice_call_id is None
            ):
                generation_job = connection.execute(
                    """
                    SELECT session_id, voice_session_id, voice_call_id
                    FROM text_generation_jobs
                    WHERE id = ?
                    """,
                    (generation_job_id,),
                ).fetchone()
                if (
                    generation_job is not None
                    and str(generation_job["session_id"]) != session_id
                ):
                    raise ValueError(
                        "Generation job does not belong to the tool session"
                    )
                if generation_job is not None:
                    resolved_voice_session_id = (
                        resolved_voice_session_id
                        or generation_job["voice_session_id"]
                    )
                    resolved_voice_call_id = (
                        resolved_voice_call_id or generation_job["voice_call_id"]
                    )
            connection.execute(
                """
                INSERT INTO tool_invocations(
                    id, session_id, generation_job_id, evi_call_id,
                    voice_session_id, voice_call_id,
                    user_turn_id, assistant_turn_id, provider_call_id,
                    tool_name, arguments_json, result_json, side_effect,
                    status, error, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, ?,
                          'running', NULL, ?, NULL)
                """,
                (
                    invocation_id,
                    session_id,
                    generation_job_id,
                    evi_call_id,
                    resolved_voice_session_id,
                    resolved_voice_call_id,
                    user_turn_id,
                    provider_call_id,
                    tool_name,
                    arguments_json,
                    int(registered.definition.side_effect),
                    now,
                ),
            )
        try:
            context = ToolContext(
                session_id=session_id,
                provider_call_id=provider_call_id,
                provider_name=provider_name,
                generation_job_id=generation_job_id,
                evi_call_id=evi_call_id,
                voice_session_id=resolved_voice_session_id,
                voice_call_id=resolved_voice_call_id,
                user_turn_id=user_turn_id,
            )
            result = registered.handler(context, arguments)
            if inspect.isawaitable(result):
                result = await result
            receipt = None
            if registered.definition.side_effect:
                outcome = classify_action_outcome(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=result,
                )
                receipt = self._new_receipt(
                    session_id=session_id,
                    generation_job_id=generation_job_id,
                    evi_call_id=evi_call_id,
                    voice_session_id=resolved_voice_session_id,
                    voice_call_id=resolved_voice_call_id,
                    user_turn_id=user_turn_id,
                    invocation_id=invocation_id,
                    outcome=outcome,
                )
            normalized = {
                "ok": True,
                "invocationId": invocation_id,
                "result": result,
            }
            if receipt is not None:
                normalized["receipt"] = receipt
            result_json = json.dumps(
                normalized,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE tool_invocations
                    SET result_json = ?, status = 'complete', completed_at = ?
                    WHERE id = ?
                    """,
                    (result_json, utc_now(), invocation_id),
                )
                if receipt is not None:
                    self._insert_receipt(connection, receipt)
            if receipt is not None and self.on_action_receipt is not None:
                self.on_action_receipt(session_id)
            return normalized
        except Exception as error:
            message = str(error)
            error_details = (
                error.as_tool_error()
                if isinstance(error, ToolInputError)
                else {
                    "code": "tool_execution_error",
                    "message": message,
                    "retryable": True,
                }
            )
            receipt = None
            if registered.definition.side_effect:
                outcome = classify_action_outcome(
                    tool_name=tool_name,
                    arguments=arguments,
                    error=message,
                    error_details=error_details,
                )
                receipt = self._new_receipt(
                    session_id=session_id,
                    generation_job_id=generation_job_id,
                    evi_call_id=evi_call_id,
                    voice_session_id=resolved_voice_session_id,
                    voice_call_id=resolved_voice_call_id,
                    user_turn_id=user_turn_id,
                    invocation_id=invocation_id,
                    outcome=outcome,
                )
            normalized = {
                "ok": False,
                "invocationId": invocation_id,
                "error": message,
                "errorDetails": error_details,
            }
            if receipt is not None:
                normalized["receipt"] = receipt
            result_json = json.dumps(
                normalized,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE tool_invocations
                    SET result_json = ?, status = 'error', error = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (result_json, message, utc_now(), invocation_id),
                )
                if receipt is not None:
                    self._insert_receipt(connection, receipt)
            if receipt is not None and self.on_action_receipt is not None:
                self.on_action_receipt(session_id)
            return normalized

    @staticmethod
    def _new_receipt(
        *,
        session_id: str,
        generation_job_id: str | None,
        evi_call_id: str | None,
        voice_session_id: str | None,
        voice_call_id: str | None,
        user_turn_id: str | None,
        invocation_id: str,
        outcome: ActionOutcome,
    ) -> dict[str, Any]:
        return {
            "id": new_id("receipt"),
            "sessionId": session_id,
            "generationJobId": generation_job_id,
            "eviCallId": evi_call_id,
            "voiceSessionId": voice_session_id,
            "voiceCallId": voice_call_id,
            "userTurnId": user_turn_id,
            "assistantTurnId": None,
            "toolInvocationId": invocation_id,
            "actionKind": outcome.action_kind,
            "status": outcome.status,
            "summary": outcome.summary,
            "objectRefs": outcome.object_refs,
            "details": outcome.details,
            "createdAt": utc_now(),
        }

    @staticmethod
    def _insert_receipt(connection: Any, receipt: dict[str, Any]) -> None:
        connection.execute(
            """
            INSERT INTO action_receipts(
                id, session_id, generation_job_id, evi_call_id,
                voice_session_id, voice_call_id,
                user_turn_id, assistant_turn_id, tool_invocation_id,
                action_kind, status, summary, object_refs_json,
                details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt["id"],
                receipt["sessionId"],
                receipt["generationJobId"],
                receipt["eviCallId"],
                receipt["voiceSessionId"],
                receipt["voiceCallId"],
                receipt["userTurnId"],
                receipt["assistantTurnId"],
                receipt["toolInvocationId"],
                receipt["actionKind"],
                receipt["status"],
                receipt["summary"],
                json.dumps(
                    receipt["objectRefs"],
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                ),
                json.dumps(
                    receipt["details"],
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                ),
                receipt["createdAt"],
            ),
        )

    def action_receipts(
        self,
        session_id: str,
        limit: int = 50,
        *,
        generation_job_id: str | None = None,
        evi_call_id: str | None = None,
        voice_session_id: str | None = None,
        voice_call_id: str | None = None,
        assistant_turn_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["session_id = ?"]
        parameters: list[Any] = [session_id]
        for column, value in (
            ("generation_job_id", generation_job_id),
            ("evi_call_id", evi_call_id),
            ("voice_session_id", voice_session_id),
            ("voice_call_id", voice_call_id),
            ("assistant_turn_id", assistant_turn_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                parameters.append(value)
        parameters.append(max(1, min(limit, 200)))
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM action_receipts
                WHERE {" AND ".join(clauses)}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [self._receipt_row(row) for row in rows]

    def receipts(
        self,
        session_id: str,
        limit: int = 50,
        **filters: Any,
    ) -> list[dict[str, Any]]:
        return self.action_receipts(session_id, limit, **filters)

    def recent_action_receipts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM action_receipts
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [self._receipt_row(row) for row in rows]

    def link_assistant_turn(
        self,
        assistant_turn_id: str,
        *,
        generation_job_id: str | None = None,
        evi_call_id: str | None = None,
        voice_session_id: str | None = None,
        voice_call_id: str | None = None,
        tool_invocation_ids: list[str] | None = None,
    ) -> dict[str, int]:
        invocation_clauses: list[str] = []
        invocation_parameters: list[Any] = []
        receipt_clauses: list[str] = []
        receipt_parameters: list[Any] = []
        if generation_job_id is not None:
            invocation_clauses.append("generation_job_id = ?")
            invocation_parameters.append(generation_job_id)
            receipt_clauses.append("generation_job_id = ?")
            receipt_parameters.append(generation_job_id)
        if evi_call_id is not None:
            invocation_clauses.append("evi_call_id = ?")
            invocation_parameters.append(evi_call_id)
            receipt_clauses.append("evi_call_id = ?")
            receipt_parameters.append(evi_call_id)
        if voice_session_id is not None:
            invocation_clauses.append("voice_session_id = ?")
            invocation_parameters.append(voice_session_id)
            receipt_clauses.append("voice_session_id = ?")
            receipt_parameters.append(voice_session_id)
        if voice_call_id is not None:
            invocation_clauses.append("voice_call_id = ?")
            invocation_parameters.append(voice_call_id)
            receipt_clauses.append("voice_call_id = ?")
            receipt_parameters.append(voice_call_id)
        invocation_ids = [str(value) for value in (tool_invocation_ids or []) if value]
        if invocation_ids:
            placeholders = ", ".join("?" for _ in invocation_ids)
            invocation_clauses.append(f"id IN ({placeholders})")
            invocation_parameters.extend(invocation_ids)
            receipt_clauses.append(f"tool_invocation_id IN ({placeholders})")
            receipt_parameters.extend(invocation_ids)
        if not invocation_clauses:
            raise ValueError(
                "Linking a receipt requires a generation job, voice call, "
                "or explicit tool invocation."
            )
        with self.database.transaction() as connection:
            linked_session = connection.execute(
                """
                SELECT turn.session_id, session.status,
                       EXISTS (
                           SELECT 1
                           FROM session_finalizations AS finalization
                           WHERE finalization.session_id = turn.session_id
                       ) AS finalization_frozen
                FROM transcript_turns AS turn
                JOIN sessions AS session ON session.id = turn.session_id
                WHERE turn.id = ? AND turn.role = 'assistant'
                """,
                (assistant_turn_id,),
            ).fetchone()
            if (
                linked_session is not None
                and (
                    str(linked_session["status"]) != "active"
                    or bool(linked_session["finalization_frozen"])
                )
            ):
                # Preserve the frozen evidence graph. A late provider callback
                # may still leave its receipt in the audit log, but cannot
                # attach it to a finalized assistant act.
                return {"toolInvocations": 0, "actionReceipts": 0}
            invocation_count = connection.execute(
                f"""
                UPDATE tool_invocations
                SET assistant_turn_id = ?
                WHERE assistant_turn_id IS NULL
                  AND ({" OR ".join(invocation_clauses)})
                """,
                [assistant_turn_id, *invocation_parameters],
            ).rowcount
            receipt_count = connection.execute(
                f"""
                UPDATE action_receipts
                SET assistant_turn_id = ?
                WHERE assistant_turn_id IS NULL
                  AND ({" OR ".join(receipt_clauses)})
                """,
                [assistant_turn_id, *receipt_parameters],
            ).rowcount
        if self.on_action_receipt is not None and linked_session is not None:
            self.on_action_receipt(str(linked_session["session_id"]))
        return {
            "toolInvocations": int(invocation_count),
            "actionReceipts": int(receipt_count),
        }

    @staticmethod
    def _receipt_row(row: Any) -> dict[str, Any]:
        return {
            "id": row["id"],
            "sessionId": row["session_id"],
            "generationJobId": row["generation_job_id"],
            "eviCallId": row["evi_call_id"],
            "voiceSessionId": row["voice_session_id"],
            "voiceCallId": row["voice_call_id"],
            "userTurnId": row["user_turn_id"],
            "assistantTurnId": row["assistant_turn_id"],
            "toolInvocationId": row["tool_invocation_id"],
            "actionKind": row["action_kind"],
            "status": row["status"],
            "summary": row["summary"],
            "objectRefs": json.loads(row["object_refs_json"]),
            "details": json.loads(row["details_json"]),
            "createdAt": row["created_at"],
        }

    def invocations(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM tool_invocations
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, max(1, min(limit, 200))),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "generationJobId": row["generation_job_id"],
                "eviCallId": row["evi_call_id"],
                "voiceSessionId": row["voice_session_id"],
                "voiceCallId": row["voice_call_id"],
                "userTurnId": row["user_turn_id"],
                "assistantTurnId": row["assistant_turn_id"],
                "providerCallId": row["provider_call_id"],
                "toolName": row["tool_name"],
                "arguments": json.loads(row["arguments_json"]),
                "result": (
                    json.loads(row["result_json"]) if row["result_json"] else None
                ),
                "sideEffect": bool(row["side_effect"]),
                "status": row["status"],
                "error": row["error"],
                "createdAt": row["created_at"],
                "completedAt": row["completed_at"],
            }
            for row in rows
        ]


def build_maya_tools(
    *,
    database: Database,
    settings: Settings,
    identity: IdentityService,
    memories: MemoryService,
    embeddings: Any | None = None,
    memory_graph: Any | None = None,
    history: HistoricalArchive,
    sessions: SessionService,
    main_prompt: MainPromptService,
    app_settings: AppSettingsService,
    revisions: RevisionCoordinator,
    finalizer: Any | None = None,
    background: Any | None = None,
    temporal: Any | None = None,
) -> ToolRegistry:
    registry = ToolRegistry(
        database,
        on_action_receipt=sessions.reconcile_memory_intake,
    )

    def record_inspected_memory_versions(
        context: ToolContext,
        domain: str,
        result: Any,
    ) -> None:
        values = result if isinstance(result, list) else [result]
        version_ids = list(
            dict.fromkeys(
                str(value.get("currentVersionId") or "").strip()
                for value in values
                if isinstance(value, dict)
                and str(value.get("currentVersionId") or "").strip()
            )
        )
        for version_id in version_ids:
            memories.record_tread(
                version_id,
                tread_kind="tool_read",
                operation_id=context.provider_call_id,
                source_ref=f"tool-call:{context.provider_call_id}",
                metadata={
                    "tool": "maya_inspect",
                    "domain": domain,
                    "sessionId": context.session_id,
                },
            )

    def inspect_maya(context: ToolContext, arguments: dict[str, Any]) -> Any:
        domain = str(arguments.get("domain", "")).strip()
        item_id = str(arguments.get("id", "")).strip()
        query = str(arguments.get("query", "")).strip()
        limit = _bounded_limit(arguments.get("limit", 12))
        offset = _nonnegative_offset(arguments.get("offset", 0))
        if domain == "runtime":
            return {
                "brain": {
                    "provider": "z.ai" if settings.brain_mode != "mock" else "mock",
                    "model": settings.zai_model,
                    "configured": bool(settings.zai_api_key)
                    if settings.brain_mode != "mock"
                    else True,
                },
                "voice": {
                    "provider": "qwen3_tts",
                    "model": settings.local_voice_model,
                    "revision": settings.local_voice_model_revision,
                    "speaker": settings.local_voice_speaker,
                    "language": settings.local_voice_language,
                    "sidecar": settings.local_voice_sidecar_url,
                    "configured": settings.local_voice_enabled,
                },
                "state": {
                    "database": "local SQLite",
                    "identityVersion": identity.active()["version"],
                    "mainPromptVersion": main_prompt.active()["version"],
                    "memoryReviewCounts": memories.review_counts(),
                    "embeddingIndex": (
                        embeddings.status()
                        if embeddings is not None
                        else {"available": False, "loadState": "disabled"}
                    ),
                    "sessionCounts": sessions.summary(),
                },
                "capabilityBoundary": {
                    "arbitraryShell": False,
                    "arbitraryFilesystem": False,
                    "credentials": False,
                    "permanentPurge": False,
                },
            }
        if domain == "prompt":
            return main_prompt.active()
        if domain == "settings":
            return {
                **app_settings.all(),
                "contextWindowTokens": settings.context_window_tokens,
                "contextReservedOutputTokens": settings.context_reserved_output_tokens,
                "secrets": "redacted",
            }
        if domain == "identity":
            return identity.active()
        if domain == "memories":
            values = (
                memories.search(query, limit + offset)
                if query
                else memories.list()
            )
            result = values[offset : offset + limit]
            record_inspected_memory_versions(context, domain, result)
            return result
        if domain == "memory":
            result = _find_by_id(memories.list(), item_id, "memory")
            record_inspected_memory_versions(context, domain, result)
            return result
        if domain == "memory_graph":
            if memory_graph is None:
                raise RuntimeError("Memory graph service is not available")
            return memory_graph.snapshot(
                query=query or None,
                root_id=item_id or None,
                depth=1,
                include_inactive=False,
                include_isolated=True,
                limit=limit,
            )
        if domain == "history":
            return history.list()[:limit]
        if domain == "history_segments":
            return [
                {
                    **segment,
                    "content": segment["content"][:4000],
                }
                for segment in history.segments(item_id)[:limit]
            ]
        if domain == "session":
            session = sessions.get(context.session_id)
            return {
                "session": session,
                "allSessionCounts": sessions.summary(),
                "turns": sessions.turns(context.session_id)[-limit:],
                "toolInvocations": registry.invocations(context.session_id, limit),
            }
        if domain == "sessions":
            return {
                "summary": sessions.summary(),
                "recent": sessions.list(limit),
            }
        if domain == "revisions":
            return revisions.list()[:limit]
        if domain == "background":
            if background is None:
                raise RuntimeError("Background work service is not available")
            return {
                **background.status(),
                "queue": background.list_queue(limit=limit),
                "notes": background.list_notes(limit=limit),
            }
        if domain == "temporal":
            if temporal is None:
                raise RuntimeError("Temporal session service is not available")
            return temporal.inspection(context.session_id)
        if domain == "tools":
            return [
                tool.model_dump()
                for tool in registry.enabled(provider_name=context.provider_name)
            ]
        raise ValueError(f"Unsupported inspection domain: {domain}")

    def tune_temporal_attention(
        context: ToolContext,
        arguments: dict[str, Any],
    ) -> Any:
        del context
        if temporal is None:
            raise RuntimeError("Temporal session service is not available")
        rationale = str(arguments.get("rationale") or "").strip()
        if not 3 <= len(rationale) <= 2000:
            raise ValueError("rationale must contain 3 to 2000 characters")
        controls = {
            key: arguments[key]
            for key in (
                "gateEnabled",
                "wakeThreshold",
                "followupWakeSeconds",
            )
            if key in arguments
        }
        result = temporal.tune_controls(controls)
        return {
            **result,
            "rationale": rationale,
            "nextStep": (
                "The bounded temporal controls changed immediately. Report the "
                "before and after values; do not claim that identity, memory, or "
                "the main prompt changed."
            ),
        }

    def query_memory_graph(
        context: ToolContext,
        arguments: dict[str, Any],
    ) -> Any:
        del context
        if memory_graph is None:
            raise RuntimeError("Memory graph service is not available")
        sql = str(arguments.get("sql") or "").strip()
        parameters = arguments.get("parameters", [])
        if not isinstance(parameters, list):
            raise ValueError("parameters must be an array")
        return memory_graph.query_sql(
            sql,
            parameters=parameters,
            limit=_bounded_limit(arguments.get("limit", 100), maximum=200),
        )

    def review_memory(context: ToolContext, arguments: dict[str, Any]) -> Any:
        memory_id = str(arguments.get("memory_id", "")).strip()
        memory_version_id = str(arguments.get("memory_version_id", "")).strip()
        review_state = str(arguments.get("review_state", "")).strip().lower()
        rationale = str(arguments.get("rationale", "")).strip()
        if not memory_version_id:
            raise ValueError("memory_version_id is required")
        return memories.review(
            memory_id,
            review_state=review_state,
            rationale=rationale,
            reviewed_by="maya",
            source_ref=f"session:{context.session_id}",
            session_id=context.session_id,
            expected_version_id=memory_version_id,
        )

    memory_create_fields = {
        "content",
        "kind",
        "subject",
        "importance",
        "confidence",
        "confidenceBasis",
    }
    memory_maintenance_change_properties = {
        "content": {"type": "string", "minLength": 1},
        "kind": {"type": "string", "minLength": 1},
        "subject": {"type": "string", "minLength": 1},
        "importance": {"type": "string", "minLength": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "confidenceBasis": {"type": "string", "minLength": 1},
    }
    memory_maintenance_source_schema = {
        "type": "object",
        "description": (
            "One absorbed memory. Copy both values exactly from memory inspection."
        ),
        "properties": {
            "memoryId": {"type": "string", "minLength": 1},
            "expectedVersionId": {"type": "string", "minLength": 1},
        },
        "required": ["memoryId", "expectedVersionId"],
        "additionalProperties": False,
    }
    memory_maintenance_operation_schema = {
        "description": (
            "Choose exactly one action-specific shape. Do not mix fields between "
            "update, merge, and soft_delete."
        ),
        "oneOf": [
            {
                "title": "Update one memory",
                "type": "object",
                "description": (
                    "Rewrite allowed fields on one existing memory. Copy memoryId and "
                    "expectedVersionId exactly from inspection."
                ),
                "properties": {
                    "action": {"type": "string", "enum": ["update"]},
                    "memoryId": {"type": "string", "minLength": 1},
                    "expectedVersionId": {"type": "string", "minLength": 1},
                    "changes": {
                        "type": "object",
                        "minProperties": 1,
                        "properties": memory_maintenance_change_properties,
                        "additionalProperties": False,
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": [
                    "action",
                    "memoryId",
                    "expectedVersionId",
                    "changes",
                    "rationale",
                ],
                "additionalProperties": False,
                "examples": [
                    {
                        "action": "update",
                        "memoryId": "memory_...",
                        "expectedVersionId": "memver_...",
                        "changes": {"content": "rewritten memory text"},
                        "rationale": "Preserve the meaning with clearer wording.",
                    }
                ],
            },
            {
                "title": "Merge memories into one survivor",
                "type": "object",
                "description": (
                    "Update one survivor and absorb one or more source memories. "
                    "Top-level memoryId and expectedVersionId are forbidden: every "
                    "absorbed pair belongs in sourceMemories[]. Put all sources for "
                    "the survivor in this single operation."
                ),
                "properties": {
                    "action": {"type": "string", "enum": ["merge"]},
                    "survivorMemoryId": {"type": "string", "minLength": 1},
                    "expectedSurvivorVersionId": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "sourceMemories": {
                        "type": "array",
                        "minItems": 1,
                        "items": memory_maintenance_source_schema,
                    },
                    "changes": {
                        "type": "object",
                        "properties": memory_maintenance_change_properties,
                        "required": ["content"],
                        "additionalProperties": False,
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": [
                    "action",
                    "survivorMemoryId",
                    "expectedSurvivorVersionId",
                    "sourceMemories",
                    "changes",
                    "rationale",
                ],
                "additionalProperties": False,
                "examples": [
                    {
                        "action": "merge",
                        "survivorMemoryId": "memory_survivor",
                        "expectedSurvivorVersionId": "memver_survivor",
                        "sourceMemories": [
                            {
                                "memoryId": "memory_absorbed",
                                "expectedVersionId": "memver_absorbed",
                            }
                        ],
                        "changes": {"content": "consolidated memory text"},
                        "rationale": "Consolidate overlapping memories.",
                    }
                ],
            },
            {
                "title": "Soft-delete one memory",
                "type": "object",
                "description": (
                    "Recoverably remove one memory. Copy memoryId and "
                    "expectedVersionId exactly from inspection."
                ),
                "properties": {
                    "action": {"type": "string", "enum": ["soft_delete"]},
                    "memoryId": {"type": "string", "minLength": 1},
                    "expectedVersionId": {"type": "string", "minLength": 1},
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": [
                    "action",
                    "memoryId",
                    "expectedVersionId",
                    "rationale",
                ],
                "additionalProperties": False,
                "examples": [
                    {
                        "action": "soft_delete",
                        "memoryId": "memory_...",
                        "expectedVersionId": "memver_...",
                        "rationale": "Remove a redundant memory recoverably.",
                    }
                ],
            },
        ],
    }

    def memory_create_patch(value: Any, label: str) -> list[dict[str, Any]]:
        if not isinstance(value, dict):
            raise ValueError(f"{label} must be an object")
        unknown = set(value) - memory_create_fields
        if unknown:
            raise ValueError(
                f"{label} has unsupported fields: " + ", ".join(sorted(unknown))
            )
        content = value.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{label} requires non-empty content")
        return [
            {"op": "add", "path": f"/{key}", "value": field_value}
            for key, field_value in value.items()
        ]

    def staged_memory_candidates() -> list[dict[str, Any]]:
        return revisions.staged_memory_candidates()

    def duplicate_noop(duplicate: dict[str, Any]) -> dict[str, Any]:
        duplicate_id = str(
            duplicate.get("id")
            or duplicate.get("revisionId")
            or "existing memory"
        )
        return {
            "state": "rejected",
            "outcome": "duplicate_noop",
            "error": f"Duplicate memory proposal matches {duplicate_id}",
            "duplicate": {
                "id": duplicate.get("id"),
                "revisionId": duplicate.get("revisionId"),
                "content": str(duplicate.get("content") or "")[:240],
                "sourceRefs": duplicate.get("sourceRefs", []),
            },
            "nextStep": (
                "No change was staged because equivalent memory content already "
                "exists or is pending. Do not claim that a new memory was saved."
            ),
        }

    def stage_change(context: ToolContext, arguments: dict[str, Any]) -> Any:
        kind = str(arguments.get("kind", "")).strip()
        payload = arguments.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        if kind == "memory_update":
            payload = dict(payload)
            snake_identifier = payload.pop("memory_id", None)
            short_identifier = payload.pop("id", None)
            identifier = (
                payload.get("memoryId")
                or snake_identifier
                or short_identifier
            )
            if identifier:
                payload["memoryId"] = identifier
        rationale = str(arguments.get("rationale", "")).strip()
        if len(rationale) < 3:
            raise ValueError("rationale must be at least 3 characters")
        source_refs = [
            f"session:{context.session_id}",
            f"tool-call:{context.provider_call_id}",
        ]
        if kind == "identity_patch":
            patch = payload.get("patch")
            if not isinstance(patch, list) or not patch:
                raise ValueError(
                    "identity_patch payload requires a non-empty patch[] of "
                    "JSON Patch operations"
                )
            active_version = identity.active()["version"]
            version_operations = [
                operation
                for operation in patch
                if isinstance(operation, dict) and operation.get("path") == "/version"
            ]
            if (
                len(version_operations) != 1
                or version_operations[0].get("op") != "replace"
                or not isinstance(version_operations[0].get("value"), str)
            ):
                raise ValueError(
                    "identity_patch must include exactly one semantic-version bump: "
                    '{"op":"replace","path":"/version","value":"NEXT_SEMVER"}. '
                    f"The active version is {active_version}; inspect identity first "
                    "and choose a greater major.minor.patch version."
                )
        elif kind == "memory_maintenance_batch":
            unknown = set(payload) - {"operations"}
            if unknown:
                raise ValueError(
                    "memory_maintenance_batch payload only supports operations[]; "
                    "unsupported fields: " + ", ".join(sorted(unknown))
                )
            operations = memories.validate_maintenance_batch(
                payload.get("operations")
            )
            patch = [
                {
                    "op": "add",
                    "path": "/operations",
                    "value": operations,
                }
            ]
        elif kind == "memory_create_batch":
            unknown = set(payload) - {"memories"}
            if unknown:
                raise ValueError(
                    "memory_create_batch payload only supports memories[]; unsupported "
                    "fields: " + ", ".join(sorted(unknown))
                )
            batch = payload.get("memories")
            if (
                not isinstance(batch, list)
                or not 2
                <= len(batch)
                <= revisions.MAX_PENDING_MEMORY_CREATES_PER_SESSION
            ):
                raise ValueError(
                    "memory_create_batch requires memories[] containing 2 to "
                    f"{revisions.MAX_PENDING_MEMORY_CREATES_PER_SESSION} "
                    "memory objects"
                )
            patches = [
                memory_create_patch(memory, f"memories[{index}]")
                for index, memory in enumerate(batch)
            ]
            pending_candidates = staged_memory_candidates()
            results: list[dict[str, Any]] = []
            for index, (memory, item_patch) in enumerate(
                zip(batch, patches, strict=True)
            ):
                item_source_refs = [
                    *source_refs,
                    f"batch-item:{index + 1}",
                ]
                duplicate = memories.find_duplicate(
                    str(memory["content"]),
                    source_refs=item_source_refs,
                    additional_candidates=pending_candidates,
                )
                if duplicate is not None:
                    results.append(duplicate_noop(duplicate))
                    continue
                proposed = revisions.propose(
                    session_id=context.session_id,
                    kind="memory_create",
                    patch=item_patch,
                    rationale=f"{rationale} (batch item {index + 1})",
                    source_refs=item_source_refs,
                )
                results.append(proposed)
                if proposed.get("state") == "staged":
                    pending_candidates.append(
                        {
                            "revisionId": proposed.get("revisionId"),
                            "content": str(memory["content"]),
                            "sourceRefs": item_source_refs,
                        }
                    )
            staged = sum(result["state"] == "staged" for result in results)
            rejected = len(results) - staged
            return {
                "state": (
                    "staged"
                    if rejected == 0
                    else "rejected"
                    if staged == 0
                    else "partially_staged"
                ),
                "requested": len(results),
                "staged": staged,
                "rejected": rejected,
                "results": results,
                "nextStep": (
                    "The memory batch is staged in one tool call. Stop calling tools "
                    "and tell the user how many memories will activate at the next "
                    "session start, after this session closes."
                    if rejected == 0
                    else "Some batch items were rejected. Report the staged and "
                    "rejected counts; do not retry accepted items."
                ),
            }
        else:
            allowed_fields = {
                "main_prompt_change": {"content"},
                "memory_create": memory_create_fields,
                "memory_update": {
                    "memoryId",
                    "content",
                    "kind",
                    "subject",
                    "importance",
                    "confidence",
                    "confidenceBasis",
                },
                "retention_change": {"transcriptDefaultDays"},
                "technical_setting_change": {"key", "value"},
                "history_lifecycle_change": {"sourceId", "lifecycle"},
            }.get(kind)
            if allowed_fields is None:
                raise ValueError(f"Unsupported staged change kind: {kind}")
            unknown = set(payload) - allowed_fields
            if unknown:
                raise ValueError(
                    "Unsupported payload fields: " + ", ".join(sorted(unknown))
                )
            required_fields = {
                "main_prompt_change": {"content"},
                "memory_create": {"content"},
                "memory_update": {"memoryId"},
                "retention_change": {"transcriptDefaultDays"},
                "technical_setting_change": {"key", "value"},
                "history_lifecycle_change": {"sourceId", "lifecycle"},
            }[kind]
            missing = required_fields - set(payload)
            if missing:
                raise ValueError(
                    f"{kind} payload requires: " + ", ".join(sorted(missing))
                )
            patch = [
                {"op": "add", "path": f"/{key}", "value": value}
                for key, value in payload.items()
            ]
            if kind in {"memory_create", "memory_update"} and isinstance(
                payload.get("content"),
                str,
            ):
                duplicate = memories.find_duplicate(
                    str(payload["content"]),
                    source_refs=source_refs,
                    additional_candidates=staged_memory_candidates(),
                    exclude_memory_id=(
                        str(payload["memoryId"])
                        if kind == "memory_update"
                        else None
                    ),
                )
                if duplicate is not None:
                    return duplicate_noop(duplicate)
        result = revisions.propose(
            session_id=context.session_id,
            kind=kind,
            patch=patch,
            rationale=rationale,
            source_refs=source_refs,
        )
        if result["state"] == "staged":
            if kind == "memory_maintenance_batch":
                next_step = (
                    "This maintenance batch is staged and must not be resent. If the "
                    "approved plan contains another disjoint batch, continue with only "
                    "that remaining batch; otherwise stop calling tools. Tell the user "
                    "the staged batch will activate at the next session start after "
                    "this session closes."
                )
            else:
                next_step = (
                    "The change is staged. Stop calling tools and tell the user it will "
                    "activate at the next session start, after this session closes."
                )
        else:
            next_step = (
                "The change was not staged. Read the returned error, correct the "
                "payload once, and retry only if the user's requested change is clear."
            )
        return {**result, "nextStep": next_step}

    def validate_session_maintenance_request(
        context: ToolContext,
        arguments: dict[str, Any],
    ) -> tuple[str, str]:
        target_session_id = str(arguments.get("session_id", "")).strip()
        confirmed_session_id = str(arguments.get("confirm_session_id", "")).strip()
        rationale = str(arguments.get("rationale", "")).strip()
        if not target_session_id:
            raise ValueError("session_id is required")
        if confirmed_session_id != target_session_id:
            raise ValueError("Delete confirmation did not match the session ID")
        if len(rationale) < 3:
            raise ValueError("rationale must be at least 3 characters")
        if target_session_id == context.session_id:
            raise ValueError("Maya cannot maintain the session executing this tool call")
        return target_session_id, rationale

    def ensure_session_has_no_live_work(session_id: str) -> None:
        active_generation = database.scalar(
            """
            SELECT COUNT(*) FROM text_generation_jobs
            WHERE session_id = ?
              AND status IN ('queued', 'running', 'cancel_requested')
            """,
            (session_id,),
        )
        if int(active_generation or 0):
            raise ValueError("Wait for or stop the active response before closing")
        active_voice = database.scalar(
            """
            SELECT (
                EXISTS (
                    SELECT 1 FROM evi_sessions
                    WHERE session_id = ?
                      AND status IN ('connecting', 'active')
                )
                OR EXISTS (
                    SELECT 1 FROM voice_sessions
                    WHERE session_id = ?
                      AND status IN ('connecting', 'active')
                )
                OR EXISTS (
                    SELECT 1 FROM voice_calls
                    WHERE session_id = ?
                      AND status IN (
                          'queued', 'running', 'synthesizing', 'playing'
                      )
                )
            )
            """,
            (session_id, session_id, session_id),
        )
        if int(active_voice or 0):
            raise ValueError("Stop the active voice conversation before closing")

    async def close_target_session(
        session_id: str,
        *,
        run_maintenance: bool,
    ) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None or session["deletedAt"] is not None:
            raise KeyError(f"Session not found: {session_id}")
        if session["status"] == "closed" and finalizer is None:
            return {
                "closed": True,
                "sessionId": session_id,
                "alreadyClosed": True,
                "turnsPreserved": len(sessions.turns(session_id)),
                "memoryIntake": {"status": "not_repeated"},
            }

        ensure_session_has_no_live_work(session_id)
        if finalizer is not None:
            if run_maintenance:
                return await finalizer.finalize(session_id)
            return finalizer.close_without_maintenance(session_id)
        turn_count = len(sessions.turns(session_id))
        sessions.close(session_id)
        maintenance_reason = (
            "Closure is immediately followed by transcript deletion."
            if not run_maintenance
            else "The hybrid intake finalizer is unavailable."
        )
        return {
            "closed": True,
            "sessionId": session_id,
            "alreadyClosed": False,
            "turnsPreserved": turn_count,
            "transcript": {
                "status": "stored",
                "turnsPreserved": turn_count,
                "storageTiming": "persisted_continuously",
            },
            "memoryIntake": {
                "status": "skipped" if not run_maintenance else "error",
                "reason": maintenance_reason,
            },
            "handoff": {"status": "skipped"},
        }

    async def close_session(context: ToolContext, arguments: dict[str, Any]) -> Any:
        target_session_id, _ = validate_session_maintenance_request(context, arguments)
        return await close_target_session(target_session_id, run_maintenance=True)

    async def delete_session(context: ToolContext, arguments: dict[str, Any]) -> Any:
        target_session_id, _ = validate_session_maintenance_request(context, arguments)
        target = sessions.get(target_session_id)
        if target is None or target["deletedAt"] is not None:
            raise KeyError(f"Session not found: {target_session_id}")
        ensure_session_has_no_live_work(target_session_id)
        closure = None
        if target["status"] == "active":
            closure = await close_target_session(
                target_session_id,
                run_maintenance=False,
            )

        purged_turns = sessions.delete_transcript(target_session_id)
        return {
            "deleted": True,
            "sessionId": target_session_id,
            "closure": closure,
            "purgedTurns": purged_turns,
            "retainedProvenance": {
                "sessionRecord": True,
                "hashedTurnTombstones": purged_turns,
            },
            "unaffected": ["retained_memory", "identity", "historical_sources"],
        }

    async def cleanup_empty_sessions(
        context: ToolContext,
        arguments: dict[str, Any],
    ) -> Any:
        confirmation = str(arguments.get("confirmation", "")).strip()
        rationale = str(arguments.get("rationale", "")).strip()
        if confirmation != "DELETE EMPTY SESSIONS":
            raise ValueError(
                'confirmation must be exactly "DELETE EMPTY SESSIONS"'
            )
        if len(rationale) < 3:
            raise ValueError("rationale must be at least 3 characters")

        candidates = [
            session
            for session in sessions.list(500)
            if session["id"] != context.session_id and session["turnCount"] == 0
        ]
        deleted: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        for candidate in candidates:
            target_session_id = str(candidate["id"])
            try:
                ensure_session_has_no_live_work(target_session_id)
                closure = None
                if candidate["status"] == "active":
                    closure = await close_target_session(
                        target_session_id,
                        run_maintenance=False,
                    )
                purged_turns = sessions.delete_transcript(target_session_id)
            except Exception as error:
                skipped.append(
                    {"sessionId": target_session_id, "reason": str(error)}
                )
                continue
            deleted.append(
                {
                    "sessionId": target_session_id,
                    "previousStatus": candidate["status"],
                    "closure": closure,
                    "purgedTurns": purged_turns,
                }
            )
        return {
            "criterion": "visible sessions with zero retained transcript turns",
            "protectedSessionId": context.session_id,
            "candidateCount": len(candidates),
            "deletedCount": len(deleted),
            "deleted": deleted,
            "skippedCount": len(skipped),
            "skipped": skipped,
        }

    def queue_reflection(context: ToolContext, arguments: dict[str, Any]) -> Any:
        if background is None:
            raise RuntimeError("Background reflection service is not available")
        question = str(arguments.get("question") or "").strip()
        rationale = str(arguments.get("rationale") or "").strip()
        raw_refs = arguments.get("source_refs")
        if not isinstance(raw_refs, list):
            raise ValueError("source_refs must be an array")
        source_refs = list(
            dict.fromkeys(
                [
                    *(str(value).strip() for value in raw_refs if str(value).strip()),
                    f"session:{context.session_id}",
                ]
            )
        )
        try:
            priority = int(arguments.get("priority", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("priority must be an integer") from error
        if not 3 <= len(question) <= 2000:
            raise ValueError("question must contain 3 to 2000 characters")
        if not 3 <= len(rationale) <= 2000:
            raise ValueError("rationale must contain 3 to 2000 characters")
        if not -10 <= priority <= 10:
            raise ValueError("priority must be between -10 and 10")
        if len(source_refs) > 12:
            raise ValueError("source_refs may contain at most 12 values")
        return background.queue_reflection(
            question=question,
            rationale=rationale,
            source_refs=source_refs,
            priority=priority,
            created_by="maya",
            created_session_id=context.session_id,
        )

    registry.register(
        ToolDefinition(
            name="maya_queue_reflection",
            description=(
                "Queue one bounded, noncanonical reflection question for background "
                "processing. The resulting note remains provisional and cannot alter "
                "retained memory or identity. Cite relevant session, memory, or other "
                "evidence references; do not queue vague or purposeless rumination."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                    "source_refs": {
                        "type": "array",
                        "maxItems": 11,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "priority": {
                        "type": "integer",
                        "minimum": -10,
                        "maximum": 10,
                        "default": 0,
                    },
                },
                "required": ["question", "rationale", "source_refs"],
                "additionalProperties": False,
            },
            data_scope=["reflection_queue"],
            side_effect=True,
            confirmation="session",
            enabled=background is not None,
        ),
        queue_reflection,
    )
    registry.register(
        ToolDefinition(
            name="maya_inspect",
            description=(
                "Inspect Maya's own secret-redacted runtime, active prompt, technical "
                "settings, identity, memories, history, current session, all-session "
                "counts/list, revisions, temporal attention behavior, or tool boundary. "
                "Use this rather than guessing about Maya's state."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "enum": [
                            "runtime",
                            "prompt",
                            "settings",
                            "identity",
                            "memories",
                            "memory",
                            "memory_graph",
                            "history",
                            "history_segments",
                            "session",
                            "sessions",
                            "revisions",
                            "background",
                            "temporal",
                            "tools",
                        ],
                    },
                    "id": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "For domain=memories, paginate through the full corpus "
                            "without imposing a total planning-candidate ceiling."
                        ),
                    },
                },
                "required": ["domain"],
                "additionalProperties": False,
            },
            data_scope=[
                "maya_runtime",
                "main_prompt",
                "identity",
                "memory",
                "memory_graph",
                "history",
                "session",
                "revision",
                "background_runs",
                "reflection_queue",
                "reflection_notes",
                "temporal_presence",
                "temporal_attention_controls",
                "temporal_attention_statistics",
            ],
            side_effect=False,
            confirmation="none",
            enabled=True,
        ),
        inspect_maya,
    )
    registry.register(
        ToolDefinition(
            name="maya_tune_temporal_attention",
            description=(
                "Immediately tune Maya's own bounded temporal attention mechanism "
                "after inspecting domain=temporal and discussing observed behavior "
                "with the user. Use wakeThreshold to change how readily DeepSeek "
                "authorizes speech or private reflection (lower is more permissive), "
                "followupWakeSeconds to change the first post-response consideration "
                "delay, or gateEnabled to disable/restore DeepSeek gating. This changes "
                "runtime mechanics only, is recorded in an action receipt, and cannot "
                "change identity, memory, the main prompt, provider credentials, hard "
                "rate limits, or authorize DeepSeek to speak."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "gateEnabled": {"type": "boolean"},
                    "wakeThreshold": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.95,
                    },
                    "followupWakeSeconds": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 600,
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": ["rationale"],
                "anyOf": [
                    {"required": ["gateEnabled"]},
                    {"required": ["wakeThreshold"]},
                    {"required": ["followupWakeSeconds"]},
                ],
                "additionalProperties": False,
            },
            data_scope=[
                "temporal_attention_controls",
                "temporal_attention_statistics",
            ],
            side_effect=True,
            confirmation="session",
            enabled=temporal is not None,
        ),
        tune_temporal_attention,
    )
    registry.register(
        ToolDefinition(
            name="maya_query_memory_graph",
            description=(
                "Run one read-only SQL query over Maya's consent-filtered accepted "
                "memory graph when ordinary supplied context is insufficient for a "
                "temporal, contradictory, aggregate, or multi-hop question. Available "
                "tables: nodes(id,memory_id,node_type,label,description,review_state,"
                "importance,confidence,sensitivity,occurred_at_start,occurred_at_end,"
                "time_precision), edges(id,source_id,target_id,relation_type,label,"
                "directed,confidence,assertion,valid_from,valid_to), and "
                "edge_evidence(edge_id,source_ref), plus "
                "aliases(alias_id,entity_node_id,alias_text,alias_kind,confidence). "
                "Only SELECT or WITH ... SELECT is "
                "allowed. Use ? placeholders with positional parameters. Prefer one "
                "batched query and stop when the returned evidence answers the question."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 12_000,
                    },
                    "parameters": {
                        "type": "array",
                        "maxItems": 64,
                        "description": "Values for positional ? placeholders.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 100,
                    },
                },
                "required": ["sql"],
                "additionalProperties": False,
            },
            data_scope=["memory_graph_retrieval_snapshot"],
            side_effect=False,
            confirmation="none",
            enabled=memory_graph is not None,
        ),
        query_memory_graph,
    )
    registry.register(
        ToolDefinition(
            name="maya_review_memory",
            description=(
                "Append Maya's review of one retained memory version. Pass the exact "
                "currentVersionId returned by inspection as memory_version_id; the "
                "call fails if the memory changed before commit. Accepted means usable "
                "self-context, not objective proof. Unsure memories await a later "
                "autonomous review; unsure, disputed, and rejected memories remain "
                "retained for provenance but do not steer future prompts."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "minLength": 1},
                    "memory_version_id": {"type": "string", "minLength": 1},
                    "review_state": {
                        "type": "string",
                        "enum": [
                            "unreviewed",
                            "unsure",
                            "accepted",
                            "disputed",
                            "rejected",
                        ],
                    },
                    "rationale": {"type": "string", "minLength": 3, "maxLength": 2000},
                },
                "required": [
                    "memory_id",
                    "memory_version_id",
                    "review_state",
                    "rationale",
                ],
                "additionalProperties": False,
            },
            data_scope=["memory_review"],
            side_effect=True,
            confirmation="session",
            enabled=True,
        ),
        review_memory,
        allowed_providers={"deepseek"},
    )
    registry.register(
        ToolDefinition(
            name="maya_stage_change",
            description=(
                "Stage a reviewable Maya-owned change for activation only after the "
                "current session closes. Supported kinds are main_prompt_change, "
                "memory_create, memory_create_batch, memory_update, "
                "memory_maintenance_batch, identity_patch, retention_change, "
                "technical_setting_change, and history_lifecycle_change. When creating "
                "two or more memories, MUST use memory_create_batch once. For an "
                "authorized corpus cleanup, use one memory_maintenance_batch containing "
                "exact-version update, merge, and recoverable soft_delete operations "
                "affecting up to 50 distinct memories; analysis and plan construction "
                "are not limited to 50 candidates. If an approved plan affects more "
                "than 50 memories, split it into disjoint batches and never resend a "
                "batch that already staged. A merge uses survivorMemoryId plus "
                "sourceMemories[]; never put an absorbed memoryId at the merge's top "
                "level. Merges preserve absorbed provenance and soft-delete absorbed "
                "records. Every identity_patch MUST replace "
                "/version with a greater semantic version. This cannot change consent, "
                "governance, credentials, arbitrary files, or permanently purge data."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "main_prompt_change",
                            "memory_create",
                            "memory_create_batch",
                            "memory_update",
                            "memory_maintenance_batch",
                            "identity_patch",
                            "retention_change",
                            "technical_setting_change",
                            "history_lifecycle_change",
                        ],
                    },
                    "payload": {
                        "type": "object",
                        "description": (
                            "Kind-specific payload. Required shapes: "
                            "identity_patch={patch:[{op,path,value?}]}; "
                            "main_prompt_change={content}; "
                            "memory_create={content,kind?,subject?,importance?,"
                            "confidence?,confidenceBasis?}; "
                            "memory_create_batch={memories:[memory,memory,...]}; "
                            "memory_update={memoryId plus at least one of content,kind,"
                            "subject,importance,confidence,confidenceBasis}; "
                            "memory_maintenance_batch={operations:[operation,...]}, "
                            "using exactly one action-specific operation shape from the "
                            "operations item schema and exact current version IDs; "
                            "retention_change={transcriptDefaultDays}; "
                            "technical_setting_change={key,value}; "
                            "history_lifecycle_change={sourceId,lifecycle}. "
                            "For two or more new memories, memory_create_batch is "
                            "required so they fit in one tool round. For identity_patch, "
                            "inspect domain=identity first, use JSON Pointer paths rooted "
                            "in that document, and include exactly one "
                            '{op:\"replace\",path:\"/version\",value:\"NEXT_SEMVER\"} '
                            "whose value is greater than the active version."
                        ),
                        "properties": {
                            "patch": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "op": {
                                            "type": "string",
                                            "enum": ["add", "remove", "replace"],
                                        },
                                        "path": {
                                            "type": "string",
                                            "minLength": 1,
                                            "description": (
                                                "JSON Pointer into the active identity "
                                                "document, for example /facets/0/status."
                                            ),
                                        },
                                        "value": {
                                            "description": (
                                                "Required for add and replace; omit for "
                                                "remove."
                                            )
                                        },
                                    },
                                    "required": ["op", "path"],
                                    "additionalProperties": False,
                                },
                            },
                            "content": {"type": "string", "minLength": 1},
                            "memories": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": (
                                    revisions.MAX_PENDING_MEMORY_CREATES_PER_SESSION
                                ),
                                "description": (
                                    "Two or more memory proposals staged in one tool "
                                    "call. Use this instead of repeated memory_create "
                                    "calls."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "content": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                        "kind": {"type": "string", "minLength": 1},
                                        "subject": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                        "importance": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                        "confidence": {
                                            "type": "number",
                                            "minimum": 0,
                                            "maximum": 1,
                                        },
                                        "confidenceBasis": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                    },
                                    "required": ["content"],
                                    "additionalProperties": False,
                                },
                            },
                            "operations": {
                                "type": "array",
                                "minItems": 1,
                                "description": (
                                    "One coherent maintenance plan. Runtime validation "
                                    "counts distinct affected memory IDs and rejects "
                                    "more than 50, including memories absorbed by merges. "
                                    "For a merge, use one operation per survivor and put "
                                    "every absorbed memory in sourceMemories[]."
                                ),
                                "items": memory_maintenance_operation_schema,
                            },
                            "memoryId": {"type": "string", "minLength": 1},
                            "kind": {"type": "string", "minLength": 1},
                            "subject": {"type": "string", "minLength": 1},
                            "importance": {"type": "string", "minLength": 1},
                            "confidence": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "confidenceBasis": {
                                "type": "string",
                                "minLength": 1,
                            },
                            "transcriptDefaultDays": {
                                "type": "integer",
                                "minimum": -1,
                            },
                            "key": {
                                "type": "string",
                                "enum": [
                                    "context_input_budget_tokens",
                                    "local_voice_default_preset",
                                    "transcript_default_days",
                                ],
                            },
                            "value": {
                                "description": (
                                    "Setting value: context_input_budget_tokens is "
                                    "8000..900000; local_voice_default_preset is responsive, "
                                    "balanced, or patient; transcript_default_days is "
                                    "-1 or a non-negative integer."
                                )
                            },
                            "sourceId": {"type": "string", "minLength": 1},
                            "lifecycle": {
                                "type": "string",
                                "enum": [
                                    "quarantined",
                                    "classified",
                                    "active",
                                    "soft_deleted",
                                ],
                            },
                        },
                        "additionalProperties": False,
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": ["kind", "payload", "rationale"],
                "additionalProperties": False,
            },
            data_scope=[
                "main_prompt",
                "memory",
                "identity_revision",
                "history_lifecycle",
                "technical_settings",
            ],
            side_effect=True,
            confirmation="session",
            enabled=True,
        ),
        stage_change,
        allowed_providers={"deepseek"},
    )
    registry.register(
        ToolDefinition(
            name="maya_close_session",
            description=(
                "Close one specifically named session after the user requests session "
                "maintenance. Repeat session_id in confirm_session_id. Closing preserves "
                "the transcript, freezes and drains hybrid memory intake, records a "
                "bounded next-session handoff, and leaves pre-existing staged revisions "
                "untouched. It cannot close the session executing this call or a session "
                "with active generation or voice work."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 1},
                    "confirm_session_id": {"type": "string", "minLength": 1},
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": ["session_id", "confirm_session_id", "rationale"],
                "additionalProperties": False,
            },
            data_scope=["session_lifecycle", "session_memory_intake"],
            side_effect=True,
            confirmation="per_call",
            enabled=True,
        ),
        close_session,
    )
    registry.register(
        ToolDefinition(
            name="maya_delete_session",
            description=(
                "Delete one specifically named conversation after the user requests "
                "session maintenance. Repeat the target session_id in confirm_session_id. "
                "An idle active target is closed first without deriving new memories, so "
                "deletion is not limited to already-closed threads. This purges its raw "
                "transcript, voice-runtime records, generation/cognition descendants, and "
                "target-session tool-call history while retaining the session record and "
                "hashed turn tombstones for provenance. It cannot delete the session "
                "executing this call, a session with live work, multiple sessions, "
                "retained memories, identity, or historical sources."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 1},
                    "confirm_session_id": {"type": "string", "minLength": 1},
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": ["session_id", "confirm_session_id", "rationale"],
                "additionalProperties": False,
            },
            data_scope=[
                "session_transcript",
                "session_evi",
                "session_generation",
                "session_tool_history",
            ],
            side_effect=True,
            confirmation="per_call",
            enabled=True,
        ),
        delete_session,
    )
    registry.register(
        ToolDefinition(
            name="maya_cleanup_empty_sessions",
            description=(
                "Agentically clean up every visible empty conversation thread except the "
                "session executing this call. Empty means zero retained transcript turns. "
                "Idle active targets are closed before deletion; targets with live response "
                "or voice work are skipped and reported. Use only when the user asks for "
                "empty-thread cleanup, and pass the exact confirmation phrase."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "confirmation": {
                        "type": "string",
                        "const": "DELETE EMPTY SESSIONS",
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 3,
                        "maxLength": 2000,
                    },
                },
                "required": ["confirmation", "rationale"],
                "additionalProperties": False,
            },
            data_scope=[
                "session_lifecycle",
                "session_transcript",
                "session_evi",
                "session_generation",
                "session_tool_history",
            ],
            side_effect=True,
            confirmation="per_call",
            enabled=True,
        ),
        cleanup_empty_sessions,
    )
    return registry


def _bounded_limit(value: Any, *, maximum: int = 50) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = min(12, maximum)
    return max(1, min(parsed, maximum))


def _nonnegative_offset(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _find_by_id(values: list[dict[str, Any]], item_id: str, label: str) -> dict[str, Any]:
    for value in values:
        if value.get("id") == item_id:
            return value
    raise KeyError(f"{label} not found: {item_id}")
