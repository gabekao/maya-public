from __future__ import annotations

import base64
import json
import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from maya.app_settings import AppSettingsService
from maya.config import Settings
from maya.db import Database
from maya.sessions import SessionService
from maya.util import new_id, utc_now

HUME_API = "https://api.hume.ai"

EVI_PRESETS: dict[str, dict[str, Any]] = {
    "responsive": {
        "label": "Responsive",
        "description": "Fast handoffs with modest protection for brief pauses.",
        "turn_detection": {
            "end_of_turn_silence_ms": 700,
            "speech_detection_threshold": 0.45,
            "prefix_padding_ms": 300,
        },
        "interruption": {"min_interruption_ms": 450},
    },
    "balanced": {
        "label": "Balanced",
        "description": "Natural conversational pauses without fragmenting a thought.",
        "turn_detection": {
            "end_of_turn_silence_ms": 1500,
            "speech_detection_threshold": 0.5,
            "prefix_padding_ms": 300,
        },
        "interruption": {"min_interruption_ms": 700},
    },
    "patient": {
        "label": "Patient",
        "description": "Long thinking pauses with fewer premature responses.",
        "turn_detection": {
            "end_of_turn_silence_ms": 2400,
            "speech_detection_threshold": 0.55,
            "prefix_padding_ms": 350,
        },
        "interruption": {"min_interruption_ms": 950},
    },
}


class EVIError(RuntimeError):
    pass


@dataclass(slots=True)
class EVIService:
    settings: Settings
    database: Database
    sessions: SessionService
    voice_lab: Any
    app_settings: AppSettingsService
    usage: Any | None = None
    temporal: Any | None = None

    def reconcile_interrupted_sessions(self, *, started_before: str) -> dict[str, int]:
        """Terminalize EVI work that could not survive a Maya service restart."""
        reason = "Interrupted by a Maya service restart."
        with self.database.transaction() as connection:
            interrupted_turns = connection.execute(
                """
                UPDATE transcript_turns
                SET delivery_state = 'interrupted',
                    heard_through = COALESCE(heard_through, 0)
                WHERE delivery_state = 'pending'
                  AND role = 'assistant'
                  AND (
                      session_id IN (
                          SELECT session_id
                          FROM evi_sessions
                          WHERE status IN ('connecting', 'active')
                            AND started_at < ?
                      )
                      OR id IN (
                          SELECT assistant_turn_id
                          FROM evi_clm_calls
                          WHERE assistant_turn_id IS NOT NULL
                            AND status = 'streaming'
                            AND created_at < ?
                      )
                  )
                """,
                (started_before, started_before),
            ).rowcount
            interrupted_calls = connection.execute(
                """
                UPDATE evi_clm_calls
                SET status = 'error',
                    phase = 'error',
                    error = COALESCE(error, ?),
                    completed_at = COALESCE(completed_at, ?)
                WHERE status = 'streaming'
                  AND created_at < ?
                """,
                (reason, started_before, started_before),
            ).rowcount
            interrupted_sessions = connection.execute(
                """
                UPDATE evi_sessions
                SET status = 'error',
                    ended_at = COALESCE(ended_at, ?)
                WHERE status IN ('connecting', 'active')
                  AND started_at < ?
                """,
                (started_before, started_before),
            ).rowcount
        return {
            "sessions": interrupted_sessions,
            "calls": interrupted_calls,
            "turns": interrupted_turns,
        }

    def configurations(self) -> dict[str, dict[str, Any]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM evi_configurations ORDER BY preset"
            ).fetchall()
        result = {
            str(row["preset"]): {
                "configId": row["config_id"],
                "configVersion": row["config_version"],
                "voiceBindingId": row["voice_binding_id"],
                "endpointUrl": row["endpoint_url"],
                "settings": json.loads(row["settings_json"]),
                "createdAt": row["created_at"],
            }
            for row in rows
        }
        if self.settings.hume_evi_config_id and "balanced" not in result:
            result["balanced"] = {
                "configId": self.settings.hume_evi_config_id,
                "configVersion": None,
                "voiceBindingId": None,
                "endpointUrl": self.settings.evi_public_url,
                "settings": EVI_PRESETS["balanced"],
                "createdAt": None,
            }
        return result

    def clm_token(self) -> str:
        if self.settings.evi_clm_bearer_token:
            return self.settings.evi_clm_bearer_token
        stored = self.database.scalar(
            "SELECT value FROM app_meta WHERE key = 'evi_clm_bearer_token'"
        )
        if stored:
            return str(stored)
        generated = secrets.token_urlsafe(48)
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO app_meta(key, value)
                VALUES ('evi_clm_bearer_token', ?)
                """,
                (generated,),
            )
            row = connection.execute(
                "SELECT value FROM app_meta WHERE key = 'evi_clm_bearer_token'"
            ).fetchone()
        return str(row["value"])

    def status(self) -> dict[str, Any]:
        binding = self.voice_lab.active_binding()
        configurations = self.configurations()
        missing: list[str] = []
        if not self.settings.hume_api_key:
            missing.append("MAYA_HUME_API_KEY")
        if not self.settings.hume_secret_key:
            missing.append("MAYA_HUME_SECRET_KEY")
        if not self.settings.evi_public_url:
            missing.append("MAYA_EVI_PUBLIC_URL")
        if not binding:
            missing.append("locked Hume voice")
        if not configurations:
            missing.append("EVI 4-mini configuration")
        can_provision = bool(
            self.settings.hume_api_key
            and self.settings.evi_public_url
            and binding
        )
        configured_default = str(
            self.app_settings.get("evi_default_preset")
        )
        return {
            "version": "4-mini",
            "configured": not missing,
            "canProvision": can_provision,
            "missing": missing,
            "publicEndpoint": self.settings.evi_public_url,
            "defaultPreset": (
                configured_default
                if configured_default in EVI_PRESETS
                else "balanced"
            ),
            "presets": {
                name: {
                    **definition,
                    "configId": configurations.get(name, {}).get("configId"),
                    "configVersion": configurations.get(name, {}).get("configVersion"),
                }
                for name, definition in EVI_PRESETS.items()
            },
            "privacy": {
                "rawAudioStoredByMaya": False,
                "transcriptsStoredLocally": True,
                "prosodyStoredLocally": True,
                "humeReceives": [
                    "microphone audio",
                    "conversation transcript",
                    "CLM response text",
                ],
                "humeDoesNotReceiveFromMaya": [
                    "identity blueprint",
                    "memory database",
                ],
            },
        }

    async def provision(self, *, replace: bool = False) -> dict[str, Any]:
        if not self.settings.hume_api_key:
            raise EVIError("MAYA_HUME_API_KEY is required.")
        endpoint = self._validated_endpoint()
        binding = self.voice_lab.active_binding()
        if not binding:
            raise EVIError("Lock a Hume voice before provisioning EVI.")
        current = self.configurations()
        if current and not replace:
            return {"created": [], "configurations": current, "reused": True}

        created: list[dict[str, Any]] = []
        headers = {
            "X-Hume-Api-Key": self.settings.hume_api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(30, connect=15)) as client:
            for preset, definition in EVI_PRESETS.items():
                payload = {
                    "version_description": (
                        "Maya custom GLM adapter with locally versioned "
                        f"{preset} conversation timing."
                    ),
                    "evi_version": "4-mini",
                    "voice": {
                        "id": binding["providerVoiceId"],
                        "provider": "CUSTOM_VOICE",
                    },
                    "language_model": {
                        "model_provider": "CUSTOM_LANGUAGE_MODEL",
                        "model_resource": endpoint,
                        "temperature": 1,
                    },
                    "ellm_model": {"allow_short_responses": False},
                    "turn_detection": definition["turn_detection"],
                    "interruption": definition["interruption"],
                    "event_messages": {
                        "on_new_chat": {"enabled": False, "text": ""},
                        "on_inactivity_timeout": {"enabled": False, "text": ""},
                        "on_max_duration_timeout": {"enabled": False, "text": ""},
                    },
                }
                existing_config = current.get(preset)
                if existing_config:
                    endpoint_url = (
                        f"{HUME_API}/v0/evi/configs/"
                        f"{existing_config['configId']}"
                    )
                else:
                    endpoint_url = f"{HUME_API}/v0/evi/configs"
                    payload = {
                        "name": f"Maya EVI 4-mini — {definition['label']}",
                        **payload,
                    }
                response = await client.post(
                    endpoint_url,
                    headers=headers,
                    json=payload,
                )
                if response.status_code >= 400:
                    raise EVIError(
                        f"Hume rejected the {preset} configuration "
                        f"({response.status_code}): {response.text[:1000]}"
                    )
                body = response.json()
                now = utc_now()
                with self.database.transaction() as connection:
                    connection.execute(
                        """
                        INSERT INTO evi_configurations(
                            preset, config_id, config_version, voice_binding_id,
                            endpoint_url, settings_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(preset) DO UPDATE SET
                            config_id = excluded.config_id,
                            config_version = excluded.config_version,
                            voice_binding_id = excluded.voice_binding_id,
                            endpoint_url = excluded.endpoint_url,
                            settings_json = excluded.settings_json,
                            created_at = excluded.created_at
                        """,
                        (
                            preset,
                            str(body["id"]),
                            int(body.get("version", 0)),
                            binding["id"],
                            endpoint,
                            json.dumps(definition, ensure_ascii=False),
                            now,
                        ),
                    )
                created.append(
                    {
                        "preset": preset,
                        "configId": body["id"],
                        "configVersion": body.get("version", 0),
                    }
                )
        return {
            "created": created,
            "configurations": self.configurations(),
            "reused": False,
        }

    async def bootstrap(self, session_id: str, preset: str) -> dict[str, Any]:
        session = self.sessions.get(session_id)
        if session is None or session["status"] != "active":
            raise EVIError("An active Maya session is required.")
        if not self.settings.hume_api_key or not self.settings.hume_secret_key:
            raise EVIError("MAYA_HUME_API_KEY and MAYA_HUME_SECRET_KEY are required.")
        config = self.configurations().get(preset)
        if config is None:
            raise EVIError(f"The {preset} EVI preset has not been provisioned.")
        binding = self.voice_lab.active_binding()
        if not binding:
            raise EVIError("No locked Hume voice is active.")

        basic = base64.b64encode(
            f"{self.settings.hume_api_key}:{self.settings.hume_secret_key}".encode()
        ).decode()
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                f"{HUME_API}/oauth2-cc/token",
                headers={
                    "Authorization": f"Basic {basic}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                data={"grant_type": "client_credentials"},
            )
        if response.status_code >= 400:
            raise EVIError(
                f"Hume access-token request failed ({response.status_code}): "
                f"{response.text[:1000]}"
            )
        token = response.json()
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO evi_sessions(
                    session_id, preset, config_id, config_version,
                    voice_binding_id, status, started_at
                ) VALUES (?, ?, ?, ?, ?, 'connecting', ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    preset = excluded.preset,
                    config_id = excluded.config_id,
                    config_version = excluded.config_version,
                    voice_binding_id = excluded.voice_binding_id,
                    status = 'connecting',
                    ended_at = NULL
                """,
                (
                    session_id,
                    preset,
                    config["configId"],
                    config["configVersion"],
                    binding["id"],
                    utc_now(),
                ),
            )
        return {
            "accessToken": token["access_token"],
            "expiresIn": token.get("expires_in", 1800),
            "configId": config["configId"],
            "configVersion": config["configVersion"],
            "customSessionId": session_id,
            "languageModelApiKey": self.clm_token(),
            "voiceId": binding["providerVoiceId"],
            "preset": preset,
        }

    def log_event(
        self,
        *,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        provider_message_id: str | None = None,
        heard_through: int | None = None,
    ) -> dict[str, Any]:
        if self.sessions.get(session_id) is None:
            raise EVIError("Maya session not found.")
        event_payload = dict(payload)
        if heard_through is not None:
            event_payload["_mayaHeardThrough"] = heard_through
        safe_payload = json.dumps(event_payload, ensure_ascii=False)[:100_000]
        event_id = new_id("evi_event")
        now = utc_now()
        turn_id: str | None = None
        schedule_followup = False
        explicit_turn_id = str(payload.get("mayaTurnId") or "").strip() or None
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO evi_events(
                    id, session_id, event_type, provider_message_id,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    event_type,
                    provider_message_id,
                    safe_payload,
                    now,
                ),
            )
            if event_type == "chat_metadata":
                connection.execute(
                    """
                    UPDATE evi_sessions
                    SET hume_chat_id = ?, hume_chat_group_id = ?, status = 'active'
                    WHERE session_id = ?
                    """,
                    (
                        payload.get("chatId"),
                        payload.get("chatGroupId"),
                        session_id,
                    ),
                )
            if event_type == "assistant_message":
                if explicit_turn_id:
                    row = connection.execute(
                        """
                        SELECT id
                        FROM transcript_turns
                        WHERE id = ? AND session_id = ? AND role = 'assistant'
                          AND delivery_state = 'pending'
                        """,
                        (explicit_turn_id, session_id),
                    ).fetchone()
                    if row:
                        turn_id = explicit_turn_id
                else:
                    row = connection.execute(
                        """
                        SELECT id, assistant_turn_id
                        FROM evi_clm_calls
                        WHERE session_id = ? AND status = 'complete'
                          AND assistant_turn_id IS NOT NULL
                          AND provider_message_id IS NULL
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        (session_id,),
                    ).fetchone()
                    if row:
                        turn_id = str(row["assistant_turn_id"])
                        connection.execute(
                            """
                            UPDATE evi_clm_calls
                            SET provider_message_id = ?
                            WHERE id = ?
                            """,
                            (provider_message_id, row["id"]),
                        )
            if event_type in {"assistant_end", "user_interruption"}:
                if explicit_turn_id:
                    row = connection.execute(
                        """
                        SELECT t.id AS assistant_turn_id, t.content,
                               t.authorship_cycle_id, 0 AS evi_call
                        FROM transcript_turns t
                        WHERE t.id = ? AND t.session_id = ?
                          AND t.role = 'assistant'
                          AND t.delivery_state = 'pending'
                        """,
                        (explicit_turn_id, session_id),
                    ).fetchone()
                else:
                    row = connection.execute(
                        """
                        SELECT c.assistant_turn_id, t.content,
                               t.authorship_cycle_id, 1 AS evi_call
                        FROM evi_clm_calls c
                        JOIN transcript_turns t ON t.id = c.assistant_turn_id
                        WHERE c.session_id = ? AND c.assistant_turn_id IS NOT NULL
                          AND t.delivery_state = 'pending'
                        ORDER BY c.created_at DESC LIMIT 1
                        """,
                        (session_id,),
                    ).fetchone()
                if row:
                    turn_id = str(row["assistant_turn_id"])
                    content = str(row["content"])
                    delivered = (
                        len(content)
                        if event_type == "assistant_end"
                        else min(len(content), max(0, heard_through or 0))
                    )
                    connection.execute(
                        """
                        UPDATE transcript_turns
                        SET delivery_state = ?, heard_through = ?
                        WHERE id = ?
                        """,
                        (
                            "complete"
                            if event_type == "assistant_end"
                            else "interrupted",
                            delivered,
                            turn_id,
                        ),
                    )
                    schedule_followup = bool(
                        event_type == "assistant_end" and row["evi_call"]
                    )
                    if (
                        event_type == "user_interruption"
                        and row["authorship_cycle_id"]
                    ):
                        connection.execute(
                            """
                            UPDATE transcript_turns
                            SET delivery_state = 'interrupted', heard_through = 0
                            WHERE session_id = ? AND role = 'assistant'
                              AND authorship_cycle_id = ?
                              AND delivery_state = 'pending'
                              AND id <> ?
                            """,
                            (
                                session_id,
                                row["authorship_cycle_id"],
                                turn_id,
                            ),
                        )
            if event_type in {"socket_close", "socket_error"}:
                connection.execute(
                    """
                    UPDATE transcript_turns
                    SET delivery_state = 'interrupted',
                        heard_through = COALESCE(heard_through, 0)
                    WHERE session_id = ? AND role = 'assistant'
                      AND delivery_state = 'pending'
                    """,
                    (session_id,),
                )
                connection.execute(
                    """
                    UPDATE evi_sessions SET status = ?, ended_at = ?
                    WHERE session_id = ?
                    """,
                    (
                        "closed" if event_type == "socket_close" else "error",
                        now,
                        session_id,
                    ),
                )
        if event_type in {"socket_close", "socket_error"} and self.usage is not None:
            self._record_connection_usage(session_id, event_id, now)
        if (
            event_type in {"user_message", "user_interruption"}
            and self.temporal is not None
        ):
            self.temporal.preempt_for_user(session_id)
        if schedule_followup and self.temporal is not None:
            self.temporal.foreground_completed(session_id, turn_id)
        return {"eventId": event_id, "turnId": turn_id}

    def _record_connection_usage(
        self,
        session_id: str,
        event_id: str,
        ended_at: str,
    ) -> None:
        with self.database.connect() as connection:
            opened = connection.execute(
                """
                SELECT created_at
                FROM evi_events
                WHERE session_id = ? AND event_type = 'socket_open'
                  AND created_at <= ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (session_id, ended_at),
            ).fetchone()
            evi_session = connection.execute(
                "SELECT hume_chat_id FROM evi_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if opened is None:
            return
        started_at = str(opened["created_at"])
        duration_ms = round(
            (
                datetime.fromisoformat(ended_at.replace("Z", "+00:00"))
                - datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            ).total_seconds()
            * 1000
        )
        chat_id = (
            str(evi_session["hume_chat_id"])
            if evi_session and evi_session["hume_chat_id"]
            else "unreported"
        )
        self.usage.record_hume_evi(
            session_id=session_id,
            duration_ms=duration_ms,
            provider_request_id=f"{chat_id}:connection:{started_at}",
            operation_id=event_id,
        )

    def activity(self, session_id: str) -> dict[str, Any]:
        if self.sessions.get(session_id) is None:
            raise EVIError("Maya session not found.")
        with self.database.connect() as connection:
            call = connection.execute(
                """
                SELECT c.id, c.status, c.phase, c.prompt_tokens_estimate,
                       c.response_shape_json, c.context_completed_at,
                       c.reasoning_started_at, c.reasoning_completed_at,
                       c.first_token_at, c.error, c.created_at, c.completed_at,
                       routes.local_plan_json, routes.status AS route_status,
                       routes.gateway_provider, routes.gateway_model,
                       routes.gateway_decision_json, routes.gateway_latency_ms,
                       routes.gateway_error, routes.selected_provider,
                       routes.selected_model, routes.thinking_type,
                       routes.reasoning_effort
                FROM evi_clm_calls c
                LEFT JOIN turn_routes routes
                  ON routes.evi_call_id = c.id
                WHERE c.session_id = ?
                ORDER BY c.created_at DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            event = connection.execute(
                """
                SELECT event_type, payload_json, created_at
                FROM evi_events
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            tool = connection.execute(
                """
                SELECT tool_name, status, created_at, completed_at
                FROM tool_invocations
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return {
            "call": (
                {
                    "id": call["id"],
                    "status": call["status"],
                    "phase": call["phase"],
                    "promptTokensEstimate": call["prompt_tokens_estimate"],
                    "responseShape": (
                        json.loads(call["response_shape_json"])
                        if call["response_shape_json"]
                        else None
                    ),
                    "turnPlan": (
                        {
                            **json.loads(call["local_plan_json"]),
                            "thinkingType": call["thinking_type"],
                            "reasoningEffort": call["reasoning_effort"],
                            "selectedProvider": call["selected_provider"],
                            "selectedModel": call["selected_model"],
                        }
                        if call["local_plan_json"]
                        else None
                    ),
                    "route": (
                        {
                            "status": call["route_status"],
                            "gatewayProvider": call["gateway_provider"],
                            "gatewayModel": call["gateway_model"],
                            "decision": (
                                json.loads(call["gateway_decision_json"])
                                if call["gateway_decision_json"]
                                else None
                            ),
                            "latencyMs": call["gateway_latency_ms"],
                            "error": call["gateway_error"],
                            "selectedProvider": call["selected_provider"],
                            "selectedModel": call["selected_model"],
                        }
                        if call["route_status"]
                        else None
                    ),
                    "contextCompletedAt": call["context_completed_at"],
                    "reasoningStartedAt": call["reasoning_started_at"],
                    "reasoningCompletedAt": call["reasoning_completed_at"],
                    "firstTokenAt": call["first_token_at"],
                    "error": call["error"],
                    "createdAt": call["created_at"],
                    "completedAt": call["completed_at"],
                    "timing": {
                        "contextMs": _duration_ms(
                            call["created_at"],
                            call["context_completed_at"],
                        ),
                        "routingMs": call["gateway_latency_ms"],
                        "timeToFirstTokenMs": _duration_ms(
                            call["created_at"],
                            call["first_token_at"],
                        ),
                        "reasoningMs": _duration_ms(
                            call["reasoning_started_at"],
                            call["reasoning_completed_at"]
                            or call["first_token_at"],
                        ),
                        "generationMs": _duration_ms(
                            call["first_token_at"],
                            call["completed_at"],
                        ),
                        "totalMs": _duration_ms(
                            call["created_at"],
                            call["completed_at"],
                        ),
                    },
                }
                if call
                else None
            ),
            "latestEvent": (
                {
                    "type": event["event_type"],
                    "createdAt": event["created_at"],
                }
                if event
                else None
            ),
            "tool": (
                {
                    "name": tool["tool_name"],
                    "status": tool["status"],
                    "createdAt": tool["created_at"],
                    "completedAt": tool["completed_at"],
                }
                if tool
                else None
            ),
        }

    def _validated_endpoint(self) -> str:
        endpoint = (self.settings.evi_public_url or "").strip().rstrip("/")
        if not endpoint.startswith("https://"):
            raise EVIError("MAYA_EVI_PUBLIC_URL must start with https://.")
        if not endpoint.endswith("/chat/completions"):
            raise EVIError("MAYA_EVI_PUBLIC_URL must end with /chat/completions.")
        return endpoint


def _duration_ms(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    start_time = datetime.fromisoformat(start.replace("Z", "+00:00"))
    end_time = datetime.fromisoformat(end.replace("Z", "+00:00"))
    return max(0, round((end_time - start_time).total_seconds() * 1000))
