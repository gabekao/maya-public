from __future__ import annotations

import asyncio
import json
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any

from maya.delivery import DeliveryPlan, suggest_delivery_plan
from maya.providers.deepseek import DeepSeekTemporalGate
from maya.response_shape import response_shape_for_tier
from maya.util import new_id, utc_now


class TemporalSessionService:
    """Presence-scoped, durable activations that may create Maya-authored turns."""

    AUTHORING_SCHEMA = {
        "messages": [
            {
                "text": "Exact visible Maya message.",
                "delivery": {
                    "stance": (
                        "neutral | bright | playful | dry | warm | tender | "
                        "concerned | steady | firm | raw | subdued | uncertain | tired"
                    ),
                    "pace": "slow | measured | natural | brisk",
                    "energy": "integer 0-4",
                    "warmth": "integer 0-4",
                    "tension": "integer 0-4",
                    "pauses": "light | natural | deliberate",
                },
            }
        ],
        "nextWakeSeconds": "integer or null",
        "workingNote": "brief provisional note or empty string",
        "reason": "brief non-private authoring summary",
    }
    REFLECTION_SCHEMA = {
        "action": "speak | wait",
        "messages": [
            {
                "text": "Exact visible Maya message. Zero to three items.",
                "delivery": "same bounded delivery object as AUTHORING_SCHEMA",
            }
        ],
        "nextWakeSeconds": "integer or null",
        "workingNote": "brief provisional note or empty string",
        "reason": "brief non-private reflection summary",
    }
    ATTENTION_TURN_LIMIT = 12
    ATTENTION_TOTAL_CONTENT_CHARS = 12_000
    ATTENTION_TURN_CONTENT_CHARS = 2_000

    def __init__(
        self,
        database: Any,
        settings: Any,
        sessions: Any,
        context: Any,
        brain: Any,
        app_settings: Any | None = None,
        temporal_gate: Any | None = None,
        usage: Any | None = None,
    ):
        self.database = database
        self.settings = settings
        self.sessions = sessions
        self.context = context
        self.brain = brain
        self.app_settings = app_settings
        self.temporal_gate = temporal_gate or DeepSeekTemporalGate(settings)
        self.usage = usage
        self._run_lock = asyncio.Lock()

    def reconcile_interrupted(self) -> dict[str, int]:
        """Do not revive a prior process's presence or in-flight cognition."""

        now = utc_now()
        with self.database.transaction() as connection:
            presences = connection.execute(
                """
                UPDATE temporal_session_presence
                SET state = 'dormant', lease_expires_at = NULL,
                    causal_generation = causal_generation + 1, updated_at = ?
                WHERE state = 'active'
                """,
                (now,),
            ).rowcount
            activations = connection.execute(
                """
                UPDATE temporal_activations
                SET status = 'superseded', completed_at = ?,
                    error = COALESCE(error, 'runtime_restarted')
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            ).rowcount
        return {"presences": presences, "activations": activations}

    def set_presence(self, session_id: str, *, active: bool) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        if session is None or session["status"] != "active":
            raise KeyError(session_id)
        if not self._enabled():
            return {
                "enabled": False,
                "sessionId": session_id,
                "state": "dormant",
                "leaseExpiresAt": None,
                "nextWakeAt": None,
                "thinking": False,
            }

        now_dt = datetime.now(UTC)
        now = self._format(now_dt)
        lease_expires_at = self._format(
            now_dt + timedelta(seconds=self._lease_seconds())
        )
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT * FROM temporal_session_presence
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            was_live = bool(
                row is not None
                and row["state"] == "active"
                and row["lease_expires_at"]
                and str(row["lease_expires_at"]) > now
            )
            generation = int(row["causal_generation"] or 0) if row else 0
            if active:
                if not was_live:
                    generation += 1
                    self._supersede_locked(
                        connection,
                        session_id,
                        now,
                        reason="presence_reopened",
                    )
                latest = connection.execute(
                    """
                    SELECT id, role, created_at
                    FROM transcript_turns
                    WHERE session_id = ? AND role IN ('user', 'assistant')
                    ORDER BY ordinal DESC
                    LIMIT 1
                    """,
                    (session_id,),
                ).fetchone()
                connection.execute(
                    """
                    INSERT INTO temporal_session_presence(
                        session_id, state, causal_generation, lease_expires_at,
                        last_user_turn_id, last_assistant_turn_id,
                        created_at, updated_at
                    ) VALUES (?, 'active', ?, ?, NULL, NULL, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        state = 'active',
                        causal_generation = excluded.causal_generation,
                        lease_expires_at = excluded.lease_expires_at,
                        updated_at = excluded.updated_at
                    """,
                    (
                        session_id,
                        generation,
                        lease_expires_at,
                        now,
                        now,
                    ),
                )
                if not was_live:
                    due_at = self._presence_activation_due_at(
                        connection,
                        session_id=session_id,
                        latest=latest,
                        now_dt=now_dt,
                    )
                    if due_at is not None:
                        self._insert_activation_locked(
                            connection,
                            session_id=session_id,
                            generation=generation,
                            trigger_kind="presence_open",
                            trigger_ref=(
                                str(latest["id"]) if latest else None
                            ),
                            due_at=due_at,
                            input_data={
                                "presenceTransition": "opened",
                                "latestRole": (
                                    str(latest["role"])
                                    if latest is not None
                                    else None
                                ),
                                "activityAware": True,
                            },
                        )
            else:
                generation += 1
                connection.execute(
                    """
                    INSERT INTO temporal_session_presence(
                        session_id, state, causal_generation, lease_expires_at,
                        last_user_turn_id, last_assistant_turn_id,
                        created_at, updated_at
                    ) VALUES (?, 'dormant', ?, NULL, NULL, NULL, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        state = 'dormant',
                        causal_generation = excluded.causal_generation,
                        lease_expires_at = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (session_id, generation, now, now),
                )
                self._supersede_locked(
                    connection,
                    session_id,
                    now,
                    reason="presence_closed",
                )
        return self.status(session_id)

    def preempt_for_user(self, session_id: str) -> None:
        """Invalidate queued/running Maya activations before storing user input."""

        now = utc_now()
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT causal_generation
                FROM temporal_session_presence
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return
            connection.execute(
                """
                UPDATE temporal_session_presence
                SET causal_generation = causal_generation + 1, updated_at = ?
                WHERE session_id = ?
                """,
                (now, session_id),
            )
            self._supersede_locked(
                connection,
                session_id,
                now,
                reason="user_input_preempted_activation",
            )

    def user_turn_committed(self, session_id: str, turn_id: str) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE temporal_session_presence
                SET last_user_turn_id = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (turn_id, utc_now(), session_id),
            )

    def foreground_completed(
        self,
        session_id: str,
        assistant_turn_id: str | None,
    ) -> None:
        if not assistant_turn_id or not self._enabled():
            return
        now_dt = datetime.now(UTC)
        now = self._format(now_dt)
        with self.database.transaction() as connection:
            presence = connection.execute(
                """
                SELECT * FROM temporal_session_presence
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if not self._presence_row_live(presence, now):
                return
            connection.execute(
                """
                UPDATE temporal_session_presence
                SET last_assistant_turn_id = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (assistant_turn_id, now, session_id),
            )
            self._supersede_queued_locked(
                connection,
                session_id,
                now,
                reason="new_foreground_completion",
            )
            self._insert_activation_locked(
                connection,
                session_id=session_id,
                generation=int(presence["causal_generation"]),
                trigger_kind="assistant_completed",
                trigger_ref=assistant_turn_id,
                due_at=self._format(
                    now_dt + timedelta(seconds=self._followup_wake_seconds())
                ),
                input_data={"foregroundAssistantTurnId": assistant_turn_id},
            )

    def status(self, session_id: str) -> dict[str, Any]:
        now = utc_now()
        with self.database.transaction() as connection:
            self._expire_locked(connection, now)
            presence = connection.execute(
                """
                SELECT * FROM temporal_session_presence
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            activation = connection.execute(
                """
                SELECT id, trigger_kind, trigger_ref, status, due_at,
                       created_at, started_at
                FROM temporal_activations
                WHERE session_id = ?
                  AND status IN ('queued', 'running')
                ORDER BY
                    CASE status WHEN 'running' THEN 0 ELSE 1 END,
                    due_at,
                    created_at
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        live = self._presence_row_live(presence, now)
        return {
            "enabled": self._enabled(),
            "sessionId": session_id,
            "state": "active" if live else "dormant",
            "leaseExpiresAt": (
                str(presence["lease_expires_at"])
                if live and presence is not None
                else None
            ),
            "causalGeneration": (
                int(presence["causal_generation"]) if presence is not None else 0
            ),
            "nextWakeAt": (
                str(activation["due_at"])
                if activation is not None and activation["status"] == "queued"
                else None
            ),
            "thinking": bool(
                activation is not None and activation["status"] == "running"
            ),
            "activation": (
                {
                    "id": activation["id"],
                    "triggerKind": activation["trigger_kind"],
                    "triggerRef": activation["trigger_ref"],
                    "status": activation["status"],
                    "dueAt": activation["due_at"],
                    "createdAt": activation["created_at"],
                    "startedAt": activation["started_at"],
                }
                if activation is not None
                else None
            ),
        }

    def controls(self) -> dict[str, Any]:
        return {
            "gateEnabled": self._gate_enabled(),
            "gateConfigured": bool(self.temporal_gate.configured),
            "gateProvider": "deepseek",
            "gateModel": self.temporal_gate.model,
            "decisionModes": ["wait", "speak", "think"],
            "wakeThreshold": self._gate_wake_threshold(),
            "followupWakeSeconds": self._followup_wake_seconds(),
            "scheduling": {
                "localDueScanSeconds": self._poll_seconds(),
                "presenceWarmupSeconds": self._presence_wake_seconds(),
                "presenceReopen": (
                    "Wait for inactivity, then consider an unchanged latest turn "
                    "at most once after a successful gate decision."
                ),
            },
            "failureBehavior": (
                "Expose the gate error and do not call the primary model."
            ),
            "hardBounds": {
                "wakeThreshold": {"minimum": 0.05, "maximum": 0.95},
                "followupWakeSeconds": {"minimum": 1, "maximum": 600},
                "maximumAgentTurnsPerHour": self._max_hourly_turns(),
            },
            "meaning": {
                "wakeThreshold": (
                    "Lower values let DeepSeek authorize speech or private reflection "
                    "more readily; higher values make temporal initiative quieter."
                ),
                "followupWakeSeconds": (
                    "Delay after a foreground Maya response before DeepSeek "
                    "chooses wait, speak, or think."
                ),
                "localDueScanSeconds": (
                    "The in-process scheduler checks SQLite for due work at this "
                    "interval; the scan itself does not call DeepSeek or GLM."
                ),
                "presenceReopen": (
                    "A recent latest turn waits until the inactivity deadline. "
                    "Reopening an unchanged turn after a completed consideration "
                    "does not call DeepSeek again."
                ),
                "speak": (
                    "The primary Maya model authors a visible contribution without "
                    "repeating the ordinary attention decision."
                ),
                "think": (
                    "The primary Maya model reflects privately and may speak, retain "
                    "a provisional note, schedule another wake, or remain silent."
                ),
            },
        }

    def tune_controls(self, values: dict[str, Any]) -> dict[str, Any]:
        if self.app_settings is None:
            raise RuntimeError("Mutable temporal controls are not available.")
        key_map = {
            "gateEnabled": "temporal_gate_enabled",
            "wakeThreshold": "temporal_gate_wake_threshold",
            "followupWakeSeconds": "temporal_followup_wake_seconds",
        }
        unknown = set(values) - set(key_map)
        if unknown:
            raise ValueError(
                "Unsupported temporal controls: "
                + ", ".join(sorted(unknown))
            )
        if not values:
            raise ValueError("At least one temporal control is required.")
        before = self.controls()
        self.app_settings.set_many(
            {
                key_map[key]: value
                for key, value in values.items()
            }
        )
        after = self.controls()
        return {
            "status": "changed",
            "changed": True,
            "before": {
                key: before[
                    {
                        "gateEnabled": "gateEnabled",
                        "wakeThreshold": "wakeThreshold",
                        "followupWakeSeconds": "followupWakeSeconds",
                    }[key]
                ]
                for key in values
            },
            "after": {
                key: after[
                    {
                        "gateEnabled": "gateEnabled",
                        "wakeThreshold": "wakeThreshold",
                        "followupWakeSeconds": "followupWakeSeconds",
                    }[key]
                ]
                for key in values
            },
        }

    def inspection(self, session_id: str) -> dict[str, Any]:
        return {
            "presence": self.status(session_id),
            "controls": self.controls(),
            "currentSessionGateStatistics": self._gate_statistics(
                session_id=session_id,
                limit=100,
            ),
            "recentGateStatistics": self._gate_statistics(
                session_id=None,
                limit=250,
            ),
        }

    def _gate_statistics(
        self,
        *,
        session_id: str | None,
        limit: int,
    ) -> dict[str, Any]:
        clauses = [
            "decision_json IS NOT NULL",
        ]
        parameters: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        parameters.append(max(1, min(limit, 500)))
        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT session_id, status AS activation_status,
                       decision_json, completed_at
                FROM temporal_activations
                WHERE {" AND ".join(clauses)}
                ORDER BY completed_at DESC, created_at DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()

        gates: list[dict[str, Any]] = []
        for row in rows:
            decision = self._json(row["decision_json"], {})
            gate = (
                decision.get("attentionGate")
                if isinstance(decision, dict)
                else None
            )
            if not isinstance(gate, dict):
                continue
            gates.append(
                {
                    "sessionId": str(row["session_id"]),
                    "completedAt": str(row["completed_at"]),
                    "activationStatus": str(row["activation_status"]),
                    "gateStatus": str(gate.get("status") or ""),
                    "gateDecision": str(gate.get("decision") or ""),
                    "finalAction": str(decision.get("action") or ""),
                    "emittedTurnCount": len(
                        decision.get("emittedTurnIds") or []
                    ),
                    "wakeScore": gate.get("wakeScore"),
                    "threshold": gate.get("threshold"),
                    "confidence": gate.get("confidence"),
                    "reasonCodes": gate.get("reasonCodes", []),
                }
            )
        successful = [
            gate for gate in gates if gate["gateStatus"] == "complete"
        ]
        wait_decisions = sum(
            gate["gateDecision"] == "wait" for gate in successful
        )
        speak_decisions = sum(
            gate["gateDecision"] == "speak" for gate in successful
        )
        think_decisions = sum(
            gate["gateDecision"] == "think" for gate in successful
        )
        legacy_primary_considerations = sum(
            gate["gateDecision"] == "wake_primary" for gate in gates
        )
        spoken_activations = sum(
            gate["finalAction"] == "speak"
            and gate["emittedTurnCount"] > 0
            for gate in gates
        )
        scores = [
            float(gate["wakeScore"])
            for gate in successful
            if isinstance(gate.get("wakeScore"), (int, float))
        ]
        return {
            "sampleSize": len(gates),
            "successfulDeepSeekDecisions": len(successful),
            "deepSeekSpeakDecisions": speak_decisions,
            "deepSeekThinkDecisions": think_decisions,
            "deepSeekWaitDecisions": wait_decisions,
            "deepSeekErrors": sum(
                gate["gateStatus"] == "error" for gate in gates
            ),
            "spokenActivations": spoken_activations,
            "silentReflections": sum(
                gate["gateDecision"] == "think"
                and gate["finalAction"] == "wait"
                for gate in gates
            ),
            "legacyPrimaryConsiderations": legacy_primary_considerations,
            "waitRate": (
                round(wait_decisions / len(successful), 4)
                if successful
                else None
            ),
            "averageWakeScore": (
                round(sum(scores) / len(scores), 4)
                if scores
                else None
            ),
            "bypassed": sum(
                gate["gateStatus"] in {"bypassed", "unconfigured"}
                for gate in gates
            ),
            "recent": gates[:10],
        }

    async def scheduler(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await self.run_due()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Activations retain their own failure. A later heartbeat or wake
                # can continue the session without killing the coordinator.
                pass
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self._poll_seconds(),
                )
            except TimeoutError:
                continue

    async def run_due(self) -> dict[str, Any] | None:
        if not self._enabled():
            return None
        async with self._run_lock:
            activation = self._claim_due()
            if activation is None:
                return None
            return await self._run_activation(activation)

    def _claim_due(self) -> dict[str, Any] | None:
        now = utc_now()
        with self.database.transaction() as connection:
            self._expire_locked(connection, now)
            row = connection.execute(
                """
                SELECT activation.*
                FROM temporal_activations AS activation
                JOIN temporal_session_presence AS presence
                  ON presence.session_id = activation.session_id
                JOIN sessions AS session
                  ON session.id = activation.session_id
                WHERE activation.status = 'queued'
                  AND activation.due_at <= ?
                  AND presence.state = 'active'
                  AND presence.lease_expires_at > ?
                  AND presence.causal_generation =
                      activation.causal_generation
                  AND session.status = 'active'
                   AND NOT EXISTS (
                       SELECT 1
                       FROM text_generation_jobs AS job
                      WHERE job.session_id = activation.session_id
                        AND job.status IN (
                             'queued', 'running', 'cancel_requested'
                         )
                   )
                   AND NOT EXISTS (
                       SELECT 1
                       FROM evi_clm_calls AS call
                       WHERE call.session_id = activation.session_id
                         AND call.status = 'streaming'
                   )
                   AND NOT EXISTS (
                       SELECT 1
                       FROM voice_calls AS call
                       WHERE call.session_id = activation.session_id
                         AND call.status IN (
                             'queued', 'running', 'synthesizing', 'playing'
                         )
                   )
                   AND NOT EXISTS (
                       SELECT 1
                       FROM transcript_turns AS pending_turn
                       WHERE pending_turn.session_id = activation.session_id
                         AND pending_turn.role = 'assistant'
                         AND pending_turn.delivery_state = 'pending'
                   )
                ORDER BY activation.due_at, activation.created_at
                LIMIT 1
                """,
                (now, now),
            ).fetchone()
            if row is None:
                return None
            changed = connection.execute(
                """
                UPDATE temporal_activations
                SET status = 'running', started_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (now, row["id"]),
            ).rowcount
            if not changed:
                return None
            return {
                "id": str(row["id"]),
                "sessionId": str(row["session_id"]),
                "causalGeneration": int(row["causal_generation"]),
                "triggerKind": str(row["trigger_kind"]),
                "triggerRef": (
                    str(row["trigger_ref"]) if row["trigger_ref"] else None
                ),
                "dueAt": str(row["due_at"]),
                "startedAt": now,
                "input": self._json(row["input_json"], {}),
            }

    async def _run_activation(
        self,
        activation: dict[str, Any],
    ) -> dict[str, Any]:
        activation_id = str(activation["id"])
        session_id = str(activation["sessionId"])
        try:
            prior_agent_turns = self._agent_turns_last_hour(session_id)
            if prior_agent_turns >= self._max_hourly_turns():
                decision = {
                    "action": "wait",
                    "messages": [],
                    "nextWakeSeconds": None,
                    "workingNote": "",
                    "reason": "mechanical_hourly_turn_limit",
                }
                return self._commit_decision(activation, decision)

            turns = self.sessions.turns(session_id)
            latest = next(
                (
                    turn
                    for turn in reversed(turns)
                    if turn["role"] in {"user", "assistant"}
                    and str(turn["content"]).strip()
                ),
                None,
            )
            elapsed_seconds = self._elapsed_since(
                latest.get("createdAt") if latest else None
            )
            working_notes = self._working_notes(session_id)
            activation_context = {
                "activationId": activation_id,
                "triggerKind": activation["triggerKind"],
                "triggerRef": activation["triggerRef"],
                "dueAt": activation["dueAt"],
                "startedAt": activation["startedAt"],
                "elapsedSinceLastAudibleTurnSeconds": elapsed_seconds,
                "lastAudibleTurn": (
                    {
                        "id": latest["id"],
                        "role": latest["role"],
                        "createdAt": latest["createdAt"],
                    }
                    if latest
                    else None
                ),
                "provisionalWorkingNotes": working_notes,
                "contract": {
                    "eitherParticipantMayInitiate": True,
                    "presenceIsActive": True,
                    "silenceMayBeUsedAsConversationalSpace": True,
                    "silenceIsNotEvidenceOfEmotionIntentOrConsent": True,
                    "messagesAreSeparateVisibleTranscriptEvents": True,
                    "workingNotesAreProvisionalAndNoncanonical": True,
                },
            }
            attention_context = self._attention_context(
                activation=activation,
                turns=turns,
                latest=latest,
                elapsed_seconds=elapsed_seconds,
                working_notes=working_notes,
            )
            attention_gate = await self._consider_attention(
                session_id=session_id,
                activation_id=activation_id,
                attention_context=attention_context,
            )
            if attention_gate["decision"] == "error":
                return self._commit_gate_error(activation, attention_gate)
            if attention_gate["decision"] == "wait":
                decision = self._normalize_decision(
                    {
                        "action": "wait",
                        "messages": [],
                        "nextWakeSeconds": attention_gate.get(
                            "suggestedNextWakeSeconds"
                        ),
                        "workingNote": "",
                        "reason": attention_gate.get("reason")
                        or "temporal_attention_gate_wait",
                    }
                )
                decision["attentionGate"] = attention_gate
                return self._commit_decision(activation, decision)

            activation_context["attentionDecision"] = {
                "provider": "deepseek",
                "decision": attention_gate["decision"],
                "wakeScore": attention_gate.get("wakeScore"),
                "threshold": attention_gate.get("threshold"),
                "reason": attention_gate.get("reason"),
                "speechAuthorized": attention_gate["decision"] == "speak",
                "reflectionAuthorized": attention_gate["decision"] == "think",
                "primaryRole": (
                    "Author the contribution without repeating the decision."
                    if attention_gate["decision"] == "speak"
                    else (
                        "Reflect privately; then speak, retain a provisional note, "
                        "schedule another wake, or remain silent."
                    )
                ),
            }
            retrieval_topic = (
                str(latest["content"])[-1200:] if latest is not None else ""
            )
            response_shape = response_shape_for_tier(
                "text",
                "brief",
                reasons=["deepseek_authorized_temporal_contribution"],
            )
            compiled = self.context.compile(
                session_id,
                retrieval_topic,
                response_mode="text",
                response_shape_override=response_shape,
                activation_context=activation_context,
            )
            self.context.log_disclosure(
                self.database,
                session_id=session_id,
                provider=self._provider_name(),
                purpose="temporal_presence",
                identity_hash=compiled["identityHash"],
                memory_ids=compiled["memoryIds"],
                source_ids=[
                    *compiled.get("sourceIds", []),
                    *[
                        f"temporal-note:{note['id']}"
                        for note in working_notes
                    ],
                ],
            )
            self.context.record_memory_treads(
                compiled,
                tread_kind="conversation",
                operation_id=activation_id,
                session_id=session_id,
                provider=self._provider_name(),
                purpose="temporal_presence",
            )
            result = await self.brain.complete_json(
                compiled["messages"],
                schema_hint=(
                    self.AUTHORING_SCHEMA
                    if attention_gate["decision"] == "speak"
                    else self.REFLECTION_SCHEMA
                ),
                usage_context={
                    "session_id": session_id,
                    "turn_id": None,
                    "purpose": "temporal_presence",
                    "operation_id": activation_id,
                },
                reasoning={"type": "enabled", "effort": "high"},
                max_output_tokens=2200,
                request_timeout_seconds=180,
            )
            decision = (
                self._normalize_authoring(result)
                if attention_gate["decision"] == "speak"
                else self._normalize_decision(result)
            )
            decision["attentionGate"] = attention_gate
            remaining_turns = max(
                0,
                self._max_hourly_turns() - prior_agent_turns,
            )
            if len(decision["messages"]) > remaining_turns:
                decision["messages"] = decision["messages"][:remaining_turns]
                if not decision["messages"]:
                    raise RuntimeError(
                        "DeepSeek authorized speech, but the hourly turn limit "
                        "left no authoring capacity."
                    )
                decision["reason"] = (
                    decision["reason"] or "bounded_by_hourly_turn_limit"
                )
            return self._commit_decision(activation, decision)
        except asyncio.CancelledError:
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE temporal_activations
                    SET status = 'queued', started_at = NULL
                    WHERE id = ? AND status = 'running'
                    """,
                    (activation_id,),
                )
            raise
        except Exception as error:
            now = utc_now()
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE temporal_activations
                    SET status = 'error', error = ?, completed_at = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (str(error), now, activation_id),
                )
            return {
                "id": activation_id,
                "sessionId": session_id,
                "status": "error",
                "error": str(error),
            }

    async def _consider_attention(
        self,
        *,
        session_id: str,
        activation_id: str,
        attention_context: dict[str, Any],
    ) -> dict[str, Any]:
        threshold = self._gate_wake_threshold()
        if str(getattr(self.settings, "brain_mode", "glm")) == "mock":
            return {
                "status": "bypassed",
                "decision": "speak",
                "reason": "mock_runtime_uses_primary_directly",
                "threshold": threshold,
            }
        if not self._gate_enabled():
            return {
                "status": "error",
                "decision": "error",
                "reason": "temporal_attention_gate_disabled",
                "threshold": threshold,
            }
        if not self.temporal_gate.configured:
            return {
                "status": "error",
                "decision": "error",
                "reason": "deepseek_temporal_attention_unconfigured",
                "threshold": threshold,
            }

        self.context.log_disclosure(
            self.database,
            session_id=session_id,
            provider="deepseek",
            purpose="temporal_attention_gate",
            identity_hash=None,
            memory_ids=[],
            source_ids=[
                *[
                    f"turn:{turn['id']}"
                    for turn in attention_context.get("recentConversation", [])
                ],
                *[
                    f"temporal-note:{note['id']}"
                    for note in attention_context.get(
                        "provisionalWorkingNotes",
                        [],
                    )
                ],
            ],
        )
        started = time.perf_counter()
        try:
            raw = await self.temporal_gate.consider(
                attention_context={
                    **attention_context,
                    "wakeThreshold": threshold,
                    "controlMeaning": (
                        "A lower threshold authorizes Maya to speak more readily; "
                        "a higher threshold makes temporal initiative quieter."
                    ),
                }
            )
            latency_ms = round((time.perf_counter() - started) * 1000)
        except Exception as error:
            latency_ms = round((time.perf_counter() - started) * 1000)
            self._record_gate_usage(
                session_id=session_id,
                activation_id=activation_id,
                raw_usage=getattr(error, "usage", None),
                provider_request_id=getattr(
                    error,
                    "provider_request_id",
                    None,
                ),
                model=str(
                    getattr(error, "model", None)
                    or self.temporal_gate.model
                ),
            )
            return {
                "status": "error",
                "decision": "error",
                "threshold": threshold,
                "latencyMs": latency_ms,
                "reason": str(error)[:400],
            }

        self._record_gate_usage(
            session_id=session_id,
            activation_id=activation_id,
            raw_usage=raw.get("providerUsage"),
            provider_request_id=raw.get("providerRequestId"),
            model=str(raw.get("providerModel") or self.temporal_gate.model),
        )
        wake_score = float(raw["wakeScore"])
        confidence = float(raw["confidence"])
        provider_decision = str(raw["decision"])
        decision = (
            provider_decision
            if wake_score >= threshold
            else "wait"
        )
        return {
            "status": "complete",
            "decision": decision,
            "providerDecision": provider_decision,
            "thresholdSuppressed": (
                provider_decision != "wait" and decision == "wait"
            ),
            "wakeScore": wake_score,
            "threshold": threshold,
            "confidence": confidence,
            "suggestedNextWakeSeconds": raw.get(
                "suggestedNextWakeSeconds"
            ),
            "reasonCodes": raw["reasonCodes"],
            "reason": raw["reason"],
            "latencyMs": latency_ms,
            "providerModel": str(
                raw.get("providerModel") or self.temporal_gate.model
            ),
            "providerRequestId": raw.get("providerRequestId"),
        }

    def _record_gate_usage(
        self,
        *,
        session_id: str,
        activation_id: str,
        raw_usage: Any,
        provider_request_id: Any,
        model: str,
    ) -> None:
        if self.usage is None or not isinstance(raw_usage, dict):
            return
        self.usage.record_tokens(
            session_id=session_id,
            turn_id=None,
            operation_id=activation_id,
            provider="deepseek",
            model=model,
            purpose="temporal_attention_gate",
            provider_request_id=(
                str(provider_request_id)
                if provider_request_id is not None
                else None
            ),
            raw_usage=raw_usage,
        )

    def _attention_context(
        self,
        *,
        activation: dict[str, Any],
        turns: list[dict[str, Any]],
        latest: dict[str, Any] | None,
        elapsed_seconds: int | None,
        working_notes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        recent: list[dict[str, Any]] = []
        remaining = self.ATTENTION_TOTAL_CONTENT_CHARS
        candidates = [
            turn
            for turn in turns
            if turn.get("role") in {"user", "assistant"}
            and str(turn.get("content") or "").strip()
        ][-self.ATTENTION_TURN_LIMIT :]
        for turn in reversed(candidates):
            content = str(turn.get("content") or "").strip()
            heard_through = turn.get("heardThrough")
            if turn.get("role") == "assistant" and heard_through is not None:
                with suppress(TypeError, ValueError):
                    content = content[: max(0, int(heard_through))]
            if not content or remaining <= 0:
                continue
            excerpt = content[-min(
                remaining,
                self.ATTENTION_TURN_CONTENT_CHARS,
            ) :]
            recent.append(
                {
                    "id": str(turn["id"]),
                    "role": str(turn["role"]),
                    "content": excerpt,
                    "createdAt": turn.get("createdAt"),
                }
            )
            remaining -= len(excerpt)
        recent.reverse()
        return {
            "activation": {
                "id": str(activation["id"]),
                "triggerKind": str(activation["triggerKind"]),
                "triggerRef": activation.get("triggerRef"),
                "dueAt": activation.get("dueAt"),
                "startedAt": activation.get("startedAt"),
            },
            "elapsedSinceLastAudibleTurnSeconds": elapsed_seconds,
            "lastAudibleTurn": (
                {
                    "id": str(latest["id"]),
                    "role": str(latest["role"]),
                    "createdAt": latest.get("createdAt"),
                }
                if latest is not None
                else None
            ),
            "recentConversation": recent,
            "provisionalWorkingNotes": [
                {
                    "id": str(note["id"]),
                    "content": str(note.get("content") or "")[:2000],
                    "createdAt": note.get("createdAt"),
                    "expiresAt": note.get("expiresAt"),
                }
                for note in working_notes[:8]
            ],
            "runtimeContract": {
                "eitherParticipantMayInitiate": True,
                "presenceIsActive": True,
                "silenceMayBeUsedAsConversationalSpace": True,
                "silenceIsNotEvidenceOfEmotionIntentOrConsent": True,
                "deepSeekDecidesNextAttentionMode": True,
                "speakSkipsASecondAttentionDecision": True,
                "thinkAuthorizesPrivatePrimaryReflection": True,
            },
        }

    def _commit_gate_error(
        self,
        activation: dict[str, Any],
        attention_gate: dict[str, Any],
    ) -> dict[str, Any]:
        activation_id = str(activation["id"])
        session_id = str(activation["sessionId"])
        reason = str(
            attention_gate.get("reason")
            or "DeepSeek temporal attention failed."
        )[:400]
        persisted = {
            "action": "wait",
            "messages": [],
            "nextWakeSeconds": None,
            "workingNote": "",
            "reason": "deepseek_attention_gate_error",
            "attentionGate": attention_gate,
            "emittedTurnIds": [],
        }
        now = utc_now()
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE temporal_activations
                SET status = 'error', decision_json = ?, error = ?,
                    completed_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (
                    json.dumps(persisted, ensure_ascii=False),
                    reason,
                    now,
                    activation_id,
                ),
            )
        return {
            "id": activation_id,
            "sessionId": session_id,
            "status": "error",
            "error": reason,
            "decision": persisted,
            "emittedTurns": [],
        }

    def _commit_decision(
        self,
        activation: dict[str, Any],
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        activation_id = str(activation["id"])
        session_id = str(activation["sessionId"])
        now = utc_now()
        with self.database.transaction() as connection:
            row = connection.execute(
                """
                SELECT activation.status, presence.state,
                       presence.lease_expires_at,
                       presence.causal_generation, session.status AS session_status
                FROM temporal_activations AS activation
                JOIN temporal_session_presence AS presence
                  ON presence.session_id = activation.session_id
                JOIN sessions AS session ON session.id = activation.session_id
                WHERE activation.id = ?
                """,
                (activation_id,),
            ).fetchone()
            still_current = bool(
                row is not None
                and row["status"] == "running"
                and row["state"] == "active"
                and row["lease_expires_at"]
                and str(row["lease_expires_at"]) > now
                and int(row["causal_generation"])
                == int(activation["causalGeneration"])
                and row["session_status"] == "active"
            )
            if not still_current:
                connection.execute(
                    """
                    UPDATE temporal_activations
                    SET status = 'superseded', completed_at = ?,
                        decision_json = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (
                        now,
                        json.dumps(decision, ensure_ascii=False),
                        activation_id,
                    ),
                )
                return {
                    "id": activation_id,
                    "sessionId": session_id,
                    "status": "superseded",
                    "emittedTurns": [],
                }

        emitted_turns: list[dict[str, Any]] = []
        if decision["action"] == "speak":
            emitted_turns = self.sessions.add_assistant_bundle(
                session_id,
                decision["messages"],
                author_provider=self._provider_name(),
                author_model=str(
                    getattr(
                        self.brain,
                        "model",
                        getattr(self.settings, "deepseek_model", "deepseek-v4-flash"),
                    )
                ),
                authorship_cycle_id=activation_id,
                trigger_kind=str(activation["triggerKind"]),
                trigger_ref=activation.get("triggerRef"),
                initiated_at=str(activation["startedAt"]),
                temporal_activation_id=activation_id,
                temporal_causal_generation=int(
                    activation["causalGeneration"]
                ),
                delivery_state=(
                    "pending"
                    if self._voice_delivery_active(session_id)
                    else "complete"
                ),
                delivery_plans=decision.get("deliveryPlans"),
            )

        now_dt = datetime.now(UTC)
        now = self._format(now_dt)
        with self.database.transaction() as connection:
            current = connection.execute(
                """
                SELECT activation.status, presence.state,
                       presence.lease_expires_at,
                       presence.causal_generation
                FROM temporal_activations AS activation
                JOIN temporal_session_presence AS presence
                  ON presence.session_id = activation.session_id
                WHERE activation.id = ?
                """,
                (activation_id,),
            ).fetchone()
            if (
                current is None
                or current["status"] != "running"
                or current["state"] != "active"
                or not current["lease_expires_at"]
                or str(current["lease_expires_at"]) <= now
                or int(current["causal_generation"])
                != int(activation["causalGeneration"])
            ):
                # A user event can arrive immediately after an atomic message
                # bundle. The already-committed bundle remains correctly ordered,
                # but no further wake may be scheduled from stale state.
                terminal_status = (
                    "complete" if emitted_turns else "superseded"
                )
                connection.execute(
                    """
                    UPDATE temporal_activations
                    SET status = ?, decision_json = ?, completed_at = ?
                    WHERE id = ? AND status IN ('running', 'superseded')
                    """,
                    (
                        terminal_status,
                        json.dumps(
                            {
                                **decision,
                                "emittedTurnIds": [
                                    turn["id"] for turn in emitted_turns
                                ],
                                "followupSuppressedByNewerEvent": True,
                            },
                            ensure_ascii=False,
                        ),
                        now,
                        activation_id,
                    ),
                )
                return {
                    "id": activation_id,
                    "sessionId": session_id,
                    "status": terminal_status,
                    "decision": decision,
                    "emittedTurns": emitted_turns,
                }

            if emitted_turns:
                connection.execute(
                    """
                    UPDATE temporal_session_presence
                    SET last_assistant_turn_id = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (emitted_turns[-1]["id"], now, session_id),
                )
            working_note = str(decision.get("workingNote") or "").strip()
            if working_note:
                connection.execute(
                    """
                    INSERT INTO temporal_working_notes(
                        id, session_id, activation_id, content, lifecycle,
                        expires_at, created_at
                    ) VALUES (?, ?, ?, ?, 'provisional', ?, ?)
                    """,
                    (
                        new_id("temporal-note"),
                        session_id,
                        activation_id,
                        working_note,
                        self._format(
                            now_dt
                            + timedelta(hours=self._note_ttl_hours())
                        ),
                        now,
                    ),
                )
            persisted_decision = {
                **decision,
                "emittedTurnIds": [turn["id"] for turn in emitted_turns],
            }
            connection.execute(
                """
                UPDATE temporal_activations
                SET status = 'complete', decision_json = ?, completed_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (
                    json.dumps(persisted_decision, ensure_ascii=False),
                    now,
                    activation_id,
                ),
            )
            next_wake = decision.get("nextWakeSeconds")
            if next_wake is not None:
                self._insert_activation_locked(
                    connection,
                    session_id=session_id,
                    generation=int(activation["causalGeneration"]),
                    trigger_kind="timer",
                    trigger_ref=activation_id,
                    due_at=self._format(
                        now_dt + timedelta(seconds=int(next_wake))
                    ),
                    input_data={
                        "priorActivationId": activation_id,
                        "priorAction": decision["action"],
                    },
                )
        return {
            "id": activation_id,
            "sessionId": session_id,
            "status": "complete",
            "decision": decision,
            "emittedTurns": emitted_turns,
        }

    def _normalize_decision(self, raw: Any) -> dict[str, Any]:
        source = raw if isinstance(raw, dict) else {}
        action = str(source.get("action") or "wait").strip().lower()
        messages_raw = source.get("messages")
        messages: list[str] = []
        delivery_plans: list[dict[str, Any]] = []
        if isinstance(messages_raw, list):
            for item in messages_raw:
                if isinstance(item, dict):
                    normalized = str(item.get("text") or "").strip()
                    delivery = DeliveryPlan.from_value(
                        item.get("delivery")
                    )
                else:
                    normalized = str(item).strip()
                    delivery = suggest_delivery_plan(normalized)
                if normalized and normalized not in messages:
                    messages.append(normalized[:4000])
                    delivery_plans.append(delivery.as_dict())
                if len(messages) >= self._max_messages():
                    break
        if action != "speak" or not messages:
            action = "wait"
            messages = []
            delivery_plans = []

        next_wake_raw = source.get("nextWakeSeconds")
        next_wake: int | None = None
        if (
            next_wake_raw is not None
            and not isinstance(next_wake_raw, bool)
        ):
            try:
                requested = int(next_wake_raw)
            except (TypeError, ValueError):
                requested = 0
            if requested > 0:
                next_wake = max(
                    self._min_wake_seconds(),
                    min(self._max_wake_seconds(), requested),
                )
        return {
            "action": action,
            "messages": messages,
            "deliveryPlans": delivery_plans,
            "nextWakeSeconds": next_wake,
            "workingNote": str(source.get("workingNote") or "").strip()[:2000],
            "reason": str(source.get("reason") or "").strip()[:400],
        }

    def _normalize_authoring(self, raw: Any) -> dict[str, Any]:
        source = raw if isinstance(raw, dict) else {}
        normalized = self._normalize_decision(
            {
                **source,
                "action": "speak",
            }
        )
        if normalized["action"] != "speak" or not normalized["messages"]:
            raise RuntimeError(
                "DeepSeek authorized speech, but the primary author returned "
                "no visible messages."
            )
        return normalized

    def _insert_activation_locked(
        self,
        connection: Any,
        *,
        session_id: str,
        generation: int,
        trigger_kind: str,
        trigger_ref: str | None,
        due_at: str,
        input_data: dict[str, Any],
    ) -> str:
        activation_id = new_id("temporal-activation")
        connection.execute(
            """
            INSERT INTO temporal_activations(
                id, session_id, causal_generation, trigger_kind, trigger_ref,
                status, due_at, input_json, decision_json, error,
                created_at, started_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, NULL, NULL, ?, NULL, NULL)
            """,
            (
                activation_id,
                session_id,
                generation,
                trigger_kind,
                trigger_ref,
                due_at,
                json.dumps(input_data, ensure_ascii=False),
                utc_now(),
            ),
        )
        return activation_id

    def _presence_activation_due_at(
        self,
        connection: Any,
        *,
        session_id: str,
        latest: Any,
        now_dt: datetime,
    ) -> str | None:
        latest_id = str(latest["id"]) if latest is not None else None
        already_considered = connection.execute(
            """
            SELECT 1
            FROM temporal_activations
            WHERE session_id = ?
              AND trigger_kind IN ('presence_open', 'assistant_completed')
              AND trigger_ref IS ?
              AND status = 'complete'
              AND decision_json IS NOT NULL
            LIMIT 1
            """,
            (session_id, latest_id),
        ).fetchone()
        if already_considered is not None:
            return None

        due_dt = now_dt + timedelta(seconds=self._presence_wake_seconds())
        if latest is not None:
            latest_at = self._parse_timestamp(latest["created_at"])
            if latest_at is not None:
                inactivity_due = latest_at + timedelta(
                    seconds=self._followup_wake_seconds()
                )
                due_dt = max(due_dt, inactivity_due)
        return self._format(due_dt)

    @staticmethod
    def _supersede_locked(
        connection: Any,
        session_id: str,
        now: str,
        *,
        reason: str,
    ) -> None:
        connection.execute(
            """
            UPDATE temporal_activations
            SET status = 'superseded', completed_at = ?,
                error = COALESCE(error, ?)
            WHERE session_id = ? AND status IN ('queued', 'running')
            """,
            (now, reason, session_id),
        )

    @staticmethod
    def _supersede_queued_locked(
        connection: Any,
        session_id: str,
        now: str,
        *,
        reason: str,
    ) -> None:
        connection.execute(
            """
            UPDATE temporal_activations
            SET status = 'superseded', completed_at = ?,
                error = COALESCE(error, ?)
            WHERE session_id = ? AND status = 'queued'
            """,
            (now, reason, session_id),
        )

    def _expire_locked(self, connection: Any, now: str) -> None:
        expired = connection.execute(
            """
            SELECT session_id
            FROM temporal_session_presence
            WHERE state = 'active'
              AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
            """,
            (now,),
        ).fetchall()
        if expired:
            connection.executemany(
                """
                UPDATE temporal_session_presence
                SET state = 'dormant', lease_expires_at = NULL,
                    causal_generation = causal_generation + 1,
                    updated_at = ?
                WHERE session_id = ?
                """,
                [(now, row["session_id"]) for row in expired],
            )
            for row in expired:
                self._supersede_locked(
                    connection,
                    str(row["session_id"]),
                    now,
                    reason="presence_lease_expired",
                )
        connection.execute(
            """
            UPDATE temporal_working_notes
            SET lifecycle = 'expired'
            WHERE lifecycle = 'provisional' AND expires_at <= ?
            """,
            (now,),
        )

    def _agent_turns_last_hour(self, session_id: str) -> int:
        since = self._format(datetime.now(UTC) - timedelta(hours=1))
        with self.database.connect() as connection:
            return int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM transcript_turns
                    WHERE session_id = ?
                      AND role = 'assistant'
                      AND authorship_cycle_id LIKE 'temporal-activation_%'
                      AND created_at >= ?
                    """,
                    (session_id, since),
                ).fetchone()[0]
            )

    def _voice_delivery_active(self, session_id: str) -> bool:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                WHERE EXISTS (
                    SELECT 1
                    FROM evi_sessions
                    WHERE session_id = ?
                      AND status IN ('connecting', 'active')
                )
                   OR EXISTS (
                    SELECT 1
                    FROM voice_sessions
                    WHERE session_id = ?
                      AND status IN ('connecting', 'active')
                )
                """,
                (session_id, session_id),
            ).fetchone()
        return row is not None

    def _working_notes(self, session_id: str) -> list[dict[str, Any]]:
        now = utc_now()
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, activation_id, content, expires_at, created_at
                FROM temporal_working_notes
                WHERE session_id = ?
                  AND lifecycle = 'provisional'
                  AND expires_at > ?
                ORDER BY created_at DESC
                LIMIT 6
                """,
                (session_id, now),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "activationId": row["activation_id"],
                "content": row["content"],
                "expiresAt": row["expires_at"],
                "createdAt": row["created_at"],
            }
            for row in reversed(rows)
        ]

    @staticmethod
    def _presence_row_live(row: Any, now: str) -> bool:
        return bool(
            row is not None
            and row["state"] == "active"
            and row["lease_expires_at"]
            and str(row["lease_expires_at"]) > now
        )

    @staticmethod
    def _elapsed_since(value: Any) -> int | None:
        parsed = TemporalSessionService._parse_timestamp(value)
        if parsed is None:
            return None
        return max(0, int((datetime.now(UTC) - parsed).total_seconds()))

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    def _enabled(self) -> bool:
        return bool(getattr(self.settings, "temporal_sessions_enabled", True))

    def _provider_name(self) -> str:
        brain_mode = str(getattr(self.settings, "brain_mode", "deepseek"))
        if brain_mode == "mock":
            return "mock"
        if brain_mode == "glm":
            return "z.ai"
        return getattr(self.brain, "provider_name", "deepseek") or "deepseek"

    def _lease_seconds(self) -> int:
        return int(getattr(self.settings, "temporal_presence_lease_seconds", 35))

    def _presence_wake_seconds(self) -> int:
        return int(getattr(self.settings, "temporal_presence_wake_seconds", 2))

    def _followup_wake_seconds(self) -> int:
        return int(
            self._app_setting(
                "temporal_followup_wake_seconds",
                getattr(self.settings, "temporal_followup_wake_seconds", 12),
            )
        )

    def _gate_enabled(self) -> bool:
        return bool(
            self._app_setting(
                "temporal_gate_enabled",
                getattr(
                    self.settings,
                    "deepseek_temporal_gate_enabled",
                    True,
                ),
            )
        )

    def _gate_wake_threshold(self) -> float:
        return float(
            self._app_setting(
                "temporal_gate_wake_threshold",
                getattr(self.settings, "temporal_gate_wake_threshold", 0.55),
            )
        )

    def _min_wake_seconds(self) -> int:
        return int(getattr(self.settings, "temporal_min_wake_seconds", 15))

    def _max_wake_seconds(self) -> int:
        return int(getattr(self.settings, "temporal_max_wake_seconds", 3600))

    def _max_messages(self) -> int:
        return int(
            getattr(self.settings, "temporal_max_messages_per_activation", 3)
        )

    def _max_hourly_turns(self) -> int:
        return int(
            getattr(self.settings, "temporal_max_agent_turns_per_hour", 12)
        )

    def _note_ttl_hours(self) -> int:
        return int(getattr(self.settings, "temporal_note_ttl_hours", 24))

    def _poll_seconds(self) -> float:
        return float(
            getattr(self.settings, "temporal_scheduler_poll_seconds", 1.0)
        )

    def _app_setting(self, key: str, fallback: Any) -> Any:
        if self.app_settings is None:
            return fallback
        try:
            return self.app_settings.get(key)
        except KeyError:
            return fallback

    @staticmethod
    def _format(value: datetime) -> str:
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")

    @staticmethod
    def _json(value: Any, default: Any) -> Any:
        try:
            parsed = json.loads(value or "")
        except (TypeError, ValueError, json.JSONDecodeError):
            return default
        return parsed
