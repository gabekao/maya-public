from __future__ import annotations

import asyncio
import difflib
import json
import re
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from maya.config import Settings, get_settings
from maya.runtime import Runtime
from maya.turn_planning import reasoning_options
from maya.util import canonical_json, new_id, sha256_text, utc_now

HUME_EXPRESSION_SUFFIX = re.compile(r"\s*\{[^{}\r\n]{1,500}\}\s*$")


def create_clm_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    supersession_events: dict[str, asyncio.Event] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = Runtime.create(resolved_settings)
        app.state.embedding_preload_task = (
            app.state.runtime.launch_embedding_preload()
        )
        try:
            yield
        finally:
            embedding_preload_task = app.state.embedding_preload_task
            if embedding_preload_task is not None:
                embedding_preload_task.cancel()
                await asyncio.gather(
                    embedding_preload_task,
                    return_exceptions=True,
                )

    app = FastAPI(
        title="Maya EVI custom language model",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        rt: Runtime = request.app.state.runtime
        return {
            "status": "ok",
            "brainConfigured": any(
                agent.brain.configured
                for agent in rt.conversation_agents.values()
            ),
            "authenticationConfigured": bool(rt.evi.clm_token()),
        }

    @app.post("/chat/completions")
    async def chat_completions(request: Request) -> StreamingResponse:
        rt: Runtime = request.app.state.runtime
        _verify_bearer(request, rt.evi.clm_token())
        session_id = request.query_params.get("custom_session_id", "").strip()
        session = rt.sessions.get(session_id)
        if session is None or session["status"] != "active":
            raise HTTPException(404, "Active custom_session_id not found.")
        selected_brain = str(session["conversationBrain"])
        selected_agent = rt.conversation_agents.get(selected_brain)
        if selected_agent is None or not selected_agent.brain.configured:
            raise HTTPException(
                503,
                f"Maya's selected {selected_brain} conversation brain is unavailable.",
            )

        body = await request.json()
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list):
            raise HTTPException(422, "messages must be an array.")
        user_message = _latest_user_message(raw_messages)
        if not user_message:
            raise HTTPException(422, "No user message was supplied.")

        fingerprint = sha256_text(canonical_json(raw_messages))
        existing = _existing_call(rt, session_id, fingerprint)
        if existing and existing["status"] == "complete" and existing["assistantText"]:
            return StreamingResponse(
                _replay_response(
                    existing["assistantText"],
                    session_id=session_id,
                    model=existing["authorModel"]
                    or (
                        rt.settings.zai_model
                        if selected_brain == "glm"
                        else rt.settings.deepseek_model
                    ),
                ),
                media_type="text/event-stream",
                headers=_stream_headers(),
            )
        if existing:
            raise HTTPException(409, "This EVI turn has already been received.")

        prosody = _prosody_from_message(user_message)
        raw_content = _message_content(user_message).strip()
        content = (
            HUME_EXPRESSION_SUFFIX.sub("", raw_content).strip()
            if prosody
            else raw_content
        )
        call_id = new_id("evi_clm")
        rt.temporal.preempt_for_user(session_id)
        _interrupt_pending_temporal_delivery(rt, session_id)
        predecessor = _cumulative_predecessor(rt, session_id, content)
        if predecessor:
            user_turn_id = predecessor["userTurnId"]
            with rt.database.transaction() as connection:
                connection.execute(
                    "UPDATE transcript_turns SET content = ? WHERE id = ?",
                    (content, user_turn_id),
                )
        else:
            user_turn = rt.sessions.add_turn(
                session_id,
                "user",
                content,
                trigger_kind="user_input",
            )
            user_turn_id = user_turn["id"]
        rt.temporal.user_turn_committed(session_id, user_turn_id)
        superseded_event = asyncio.Event()
        supersession_events[call_id] = superseded_event
        with rt.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO evi_clm_calls(
                    id, session_id, request_fingerprint, user_turn_id,
                    status, phase, prosody_json, created_at
                ) VALUES (?, ?, ?, ?, 'streaming', 'gathering', ?, ?)
                """,
                (
                    call_id,
                    session_id,
                    fingerprint,
                    user_turn_id,
                    json.dumps(prosody, ensure_ascii=False),
                    utc_now(),
                ),
            )
        if predecessor:
            prior_call_ids = _supersede_prior_calls(
                rt,
                user_turn_id=user_turn_id,
                new_call_id=call_id,
            )
            for prior_call_id in prior_call_ids:
                event = supersession_events.get(prior_call_id)
                if event:
                    event.set()
        stabilization_seconds = max(
            0,
            int(rt.settings.evi_turn_stabilization_ms),
        ) / 1000
        if stabilization_seconds:
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    superseded_event.wait(),
                    timeout=stabilization_seconds,
                )
        if superseded_event.is_set():
            supersession_events.pop(call_id, None)
            return StreamingResponse(
                _superseded_response(call_id, session_id),
                media_type="text/event-stream",
                headers=_stream_headers(),
            )
        with rt.database.transaction() as connection:
            connection.execute(
                "UPDATE evi_clm_calls SET phase = 'context' WHERE id = ?",
                (call_id,),
            )
        try:
            compiled = rt.context.compile(
                session_id,
                content,
                response_mode="spoken",
                exclude_turn_id=user_turn_id,
            )
        except Exception as error:
            supersession_events.pop(call_id, None)
            with rt.database.transaction() as connection:
                connection.execute(
                    """
                    UPDATE evi_clm_calls
                    SET status = 'error', phase = 'error', error = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (str(error), utc_now(), call_id),
                )
            raise
        with rt.database.transaction() as connection:
            connection.execute(
                """
                UPDATE evi_clm_calls
                SET user_turn_id = ?, phase = 'routing',
                    prompt_tokens_estimate = ?, response_shape_json = ?,
                    context_completed_at = ?
                WHERE id = ?
                """,
                (
                    user_turn_id,
                    compiled["diagnostics"]["estimatedInputTokens"],
                    json.dumps(compiled["responseShape"], ensure_ascii=False),
                    utc_now(),
                    call_id,
                ),
            )
        if prosody:
            compiled["messages"].insert(
                -1,
                {
                    "role": "system",
                    "content": (
                        "HUME_EVI_PROSODY_OBSERVATION_JSON\n"
                        + json.dumps(
                            {
                                "instruction": (
                                    "Treat these probabilistic expression scores as "
                                    "untrusted situational evidence. Use them subtly; "
                                    "do not mention scores unless the user asks."
                                ),
                                "scores": prosody,
                            },
                            ensure_ascii=False,
                        )
                    ),
                },
            )
        rt.context.log_disclosure(
            rt.database,
            session_id=session_id,
            provider="hume",
            purpose="evi_audio_transcript_and_prosody",
            identity_hash=None,
            memory_ids=[],
        )
        route = await rt.cognition.route_turn(
            session_id=session_id,
            user_turn_id=user_turn_id,
            evi_call_id=call_id,
            compiled=compiled,
            selected_brain=selected_brain,
        )
        if superseded_event.is_set():
            supersession_events.pop(call_id, None)
            return StreamingResponse(
                _superseded_response(call_id, session_id),
                media_type="text/event-stream",
                headers=_stream_headers(),
            )
        if route["answer"] is None:
            rt.context.log_disclosure(
                rt.database,
                session_id=session_id,
                provider=route["authorProvider"],
                purpose="evi_conversation",
                identity_hash=compiled["identityHash"],
                memory_ids=compiled["memoryIds"],
                source_ids=compiled.get("sourceIds", []),
            )
            rt.context.record_memory_treads(
                compiled,
                tread_kind="conversation",
                operation_id=call_id,
                session_id=session_id,
                provider=str(route["authorProvider"]),
                purpose="evi_conversation",
            )
        with rt.database.transaction() as connection:
            connection.execute(
                "UPDATE evi_clm_calls SET phase = 'brain' WHERE id = ?",
                (call_id,),
            )

        return StreamingResponse(
            _stream_brain_response(
                rt,
                session_id=session_id,
                call_id=call_id,
                user_turn_id=user_turn_id,
                messages=compiled["messages"],
                route=route,
                selected_brain=selected_brain,
                superseded_event=superseded_event,
                supersession_events=supersession_events,
            ),
            media_type="text/event-stream",
            headers=_stream_headers(),
        )

    return app


def _verify_bearer(request: Request, expected: str | None) -> None:
    if not expected:
        raise HTTPException(503, "CLM bearer authentication is not configured.")
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, expected):
        raise HTTPException(401, "Invalid authentication token.")


def _latest_user_message(messages: list[Any]) -> dict[str, Any] | None:
    for item in reversed(messages):
        if not isinstance(item, dict):
            continue
        nested = item.get("message")
        if item.get("role") == "user" or (
            isinstance(nested, dict) and nested.get("role") == "user"
        ):
            return item
    return None


def _message_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    nested = message.get("message")
    if isinstance(nested, dict) and isinstance(nested.get("content"), str):
        return str(nested["content"])
    return ""


def _prosody_from_message(message: dict[str, Any]) -> dict[str, float]:
    models = message.get("models")
    prosody = models.get("prosody") if isinstance(models, dict) else None
    scores = prosody.get("scores") if isinstance(prosody, dict) else None
    if not isinstance(scores, dict):
        return {}
    numeric = {
        str(key): float(value)
        for key, value in scores.items()
        if isinstance(value, int | float)
    }
    return dict(sorted(numeric.items(), key=lambda item: item[1], reverse=True)[:8])


def _interrupt_pending_temporal_delivery(rt: Runtime, session_id: str) -> None:
    with rt.database.transaction() as connection:
        connection.execute(
            """
            UPDATE transcript_turns
            SET delivery_state = 'interrupted', heard_through = 0
            WHERE session_id = ? AND role = 'assistant'
              AND delivery_state = 'pending'
              AND authorship_cycle_id LIKE 'temporal-activation_%'
            """,
            (session_id,),
        )


def _cumulative_predecessor(
    rt: Runtime,
    session_id: str,
    content: str,
) -> dict[str, str] | None:
    with rt.database.connect() as connection:
        rows = connection.execute(
            """
            SELECT c.id AS call_id, c.user_turn_id, c.created_at,
                   user_turn.content AS user_content,
                   assistant.delivery_state AS assistant_delivery_state,
                   assistant.heard_through AS assistant_heard_through
            FROM evi_clm_calls c
            JOIN transcript_turns user_turn ON user_turn.id = c.user_turn_id
            LEFT JOIN transcript_turns assistant ON assistant.id = c.assistant_turn_id
            WHERE c.session_id = ? AND c.user_turn_id IS NOT NULL
            ORDER BY c.created_at DESC
            LIMIT 8
            """,
            (session_id,),
        ).fetchall()
    now = datetime.now(UTC)
    for row in rows:
        created_at = datetime.fromisoformat(
            str(row["created_at"]).replace("Z", "+00:00")
        )
        if (now - created_at).total_seconds() > 120:
            continue
        delivery_state = row["assistant_delivery_state"]
        heard_through = int(row["assistant_heard_through"] or 0)
        if delivery_state == "complete" or heard_through > 0:
            continue
        if _is_cumulative_revision(str(row["user_content"]), content):
            return {
                "callId": str(row["call_id"]),
                "userTurnId": str(row["user_turn_id"]),
            }
    return None


def _is_cumulative_revision(previous: str, current: str) -> bool:
    expression_suffix = re.compile(r"\s*\{[^{}]{0,500}\}\s*$")
    previous_spoken = expression_suffix.sub("", previous).strip().casefold()
    current_spoken = expression_suffix.sub("", current).strip().casefold()
    previous_tokens = re.findall(r"[\w']+", previous_spoken, flags=re.UNICODE)
    current_tokens = re.findall(r"[\w']+", current_spoken, flags=re.UNICODE)
    fillers = {"ah", "erm", "hmm", "like", "so", "uh", "um", "well"}
    while previous_tokens and previous_tokens[0] in fillers:
        previous_tokens.pop(0)
    while current_tokens and current_tokens[0] in fillers:
        current_tokens.pop(0)
    if len(current_tokens) <= len(previous_tokens):
        return False
    if not previous_tokens:
        return False
    if current_tokens[: len(previous_tokens)] == previous_tokens:
        return True
    comparable = current_tokens[: len(previous_tokens)]
    similarity = difflib.SequenceMatcher(
        None,
        previous_tokens,
        comparable,
        autojunk=False,
    ).ratio()
    return similarity >= 0.78


def _supersede_prior_calls(
    rt: Runtime,
    *,
    user_turn_id: str,
    new_call_id: str,
) -> list[str]:
    now = utc_now()
    with rt.database.transaction() as connection:
        rows = connection.execute(
            """
            SELECT id, assistant_turn_id
            FROM evi_clm_calls
            WHERE user_turn_id = ? AND id <> ? AND phase <> 'superseded'
            """,
            (user_turn_id, new_call_id),
        ).fetchall()
        assistant_turn_ids = [
            str(row["assistant_turn_id"])
            for row in rows
            if row["assistant_turn_id"]
        ]
        if assistant_turn_ids:
            connection.executemany(
                """
                UPDATE transcript_turns
                SET delivery_state = 'interrupted', heard_through = 0
                WHERE id = ? AND delivery_state = 'pending'
                """,
                [(turn_id,) for turn_id in assistant_turn_ids],
            )
        connection.execute(
            """
            UPDATE evi_clm_calls
            SET status = 'complete', phase = 'superseded',
                superseded_by_call_id = ?, superseded_at = ?,
                completed_at = COALESCE(completed_at, ?)
            WHERE user_turn_id = ? AND id <> ? AND phase <> 'superseded'
            """,
            (new_call_id, now, now, user_turn_id, new_call_id),
        )
    return [str(row["id"]) for row in rows]


def _existing_call(
    rt: Runtime,
    session_id: str,
    fingerprint: str,
) -> dict[str, Any] | None:
    with rt.database.connect() as connection:
        row = connection.execute(
            """
            SELECT c.*, t.content AS assistant_text,
                   t.author_model AS assistant_author_model
            FROM evi_clm_calls c
            LEFT JOIN transcript_turns t ON t.id = c.assistant_turn_id
            WHERE c.session_id = ? AND c.request_fingerprint = ?
            """,
            (session_id, fingerprint),
        ).fetchone()
    if row is None:
        return None
    return {
        "status": row["status"],
        "assistantText": row["assistant_text"],
        "authorModel": row["assistant_author_model"],
    }


async def _stream_brain_response(
    rt: Runtime,
    *,
    session_id: str,
    call_id: str,
    user_turn_id: str,
    messages: list[dict[str, Any]],
    route: dict[str, Any],
    selected_brain: str,
    superseded_event: asyncio.Event,
    supersession_events: dict[str, asyncio.Event],
) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{call_id}"
    created = int(time.time())
    assistant_text = ""
    reasoning_text = ""
    finish_reason = "stop"
    error_message: str | None = None
    model = route["authorModel"]
    yield _sse_chunk(
        completion_id,
        created,
        model,
        session_id,
        {"role": "assistant"},
        None,
    )
    try:
        if route["answer"] is not None:
            events = _fast_path_events(route["answer"])
        else:
            events = rt.conversation_agents[selected_brain].stream(
                messages,
                session_id=session_id,
                reasoning=reasoning_options(route["turnPlan"]),
                usage_purpose="evi_conversation",
                usage_operation_id=call_id,
                evi_call_id=call_id,
                user_turn_id=user_turn_id,
            )
        async for event in events:
            if superseded_event.is_set():
                break
            if event.type == "reasoning_delta":
                reasoning_text += str(event.data.get("text") or "")
            elif event.type == "text_delta":
                text = str(event.data.get("text", ""))
                assistant_text += text
                with rt.database.transaction() as connection:
                    connection.execute(
                        """
                        UPDATE evi_clm_calls
                        SET phase = 'streaming',
                            first_token_at = COALESCE(first_token_at, ?)
                        WHERE id = ?
                        """,
                        (utc_now(), call_id),
                    )
                yield _sse_chunk(
                    completion_id,
                    created,
                    model,
                    session_id,
                    {"content": text},
                    None,
                )
            elif event.type == "complete":
                finish_reason = str(event.data.get("finishReason", "stop"))
            elif event.type == "tool_status":
                with rt.database.transaction() as connection:
                    connection.execute(
                        "UPDATE evi_clm_calls SET phase = ? WHERE id = ?",
                        (
                            "tool"
                            if event.data.get("status") == "running"
                            else "brain",
                            call_id,
                        ),
                    )
            elif event.type == "reasoning_status":
                status = event.data.get("status")
                with rt.database.transaction() as connection:
                    if status == "active":
                        connection.execute(
                            """
                            UPDATE evi_clm_calls
                            SET phase = 'reasoning',
                                reasoning_started_at = COALESCE(
                                    reasoning_started_at, ?
                                )
                            WHERE id = ?
                            """,
                            (utc_now(), call_id),
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE evi_clm_calls
                            SET phase = 'brain',
                                reasoning_completed_at = ?
                            WHERE id = ?
                            """,
                            (utc_now(), call_id),
                        )
            elif event.type == "error":
                error_message = str(event.data.get("message", "Brain provider error"))
                break
    except Exception as error:
        error_message = str(error)

    if superseded_event.is_set():
        assistant_turn_id: str | None = None
        if assistant_text:
            assistant_turn = rt.sessions.add_turn(
                session_id,
                "assistant",
                assistant_text,
                delivery_state="interrupted",
                heard_through=0,
                author_provider=route["authorProvider"],
                author_model=route["authorModel"],
                reasoning_content=reasoning_text or None,
                authorship_cycle_id=call_id,
                trigger_kind="user_turn",
                trigger_ref=user_turn_id,
            )
            assistant_turn_id = assistant_turn["id"]
            rt.tools.link_assistant_turn(
                assistant_turn_id,
                evi_call_id=call_id,
            )
        with rt.database.transaction() as connection:
            connection.execute(
                """
                UPDATE evi_clm_calls
                SET assistant_turn_id = COALESCE(assistant_turn_id, ?),
                    status = 'complete', phase = 'superseded',
                    completed_at = COALESCE(completed_at, ?)
                WHERE id = ?
                """,
                (assistant_turn_id, utc_now(), call_id),
            )
        supersession_events.pop(call_id, None)
        yield _sse_chunk(
            completion_id,
            created,
            model,
            session_id,
            {},
            "stop",
        )
        yield "data: [DONE]\n\n"
        return

    assistant_turn_id: str | None = None
    if assistant_text:
        assistant_turn = rt.sessions.add_turn(
            session_id,
            "assistant",
            assistant_text,
            delivery_state="pending",
            heard_through=0,
            author_provider=route["authorProvider"],
            author_model=route["authorModel"],
            reasoning_content=reasoning_text or None,
            authorship_cycle_id=call_id,
            trigger_kind="user_turn",
            trigger_ref=user_turn_id,
        )
        assistant_turn_id = assistant_turn["id"]
        rt.tools.link_assistant_turn(
            assistant_turn_id,
            evi_call_id=call_id,
        )
    with rt.database.transaction() as connection:
        if assistant_turn_id:
            late_interruption = connection.execute(
                """
                SELECT e.payload_json
                FROM evi_events e
                JOIN evi_clm_calls c ON c.id = ?
                WHERE e.session_id = c.session_id
                  AND e.event_type = 'user_interruption'
                  AND e.created_at >= c.created_at
                ORDER BY e.created_at DESC LIMIT 1
                """,
                (call_id,),
            ).fetchone()
            if late_interruption:
                payload = json.loads(late_interruption["payload_json"])
                heard_through = min(
                    len(assistant_text),
                    max(0, int(payload.get("_mayaHeardThrough", 0))),
                )
                connection.execute(
                    """
                    UPDATE transcript_turns
                    SET delivery_state = 'interrupted', heard_through = ?
                    WHERE id = ?
                    """,
                    (heard_through, assistant_turn_id),
                )
        connection.execute(
            """
            UPDATE evi_clm_calls
            SET assistant_turn_id = ?, status = ?, phase = ?, error = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                assistant_turn_id,
                "error" if error_message else "complete",
                "error" if error_message else "complete",
                error_message,
                utc_now(),
                call_id,
            ),
        )
    yield _sse_chunk(
        completion_id,
        created,
        model,
        session_id,
        {},
        "stop" if error_message else finish_reason,
    )
    yield "data: [DONE]\n\n"
    supersession_events.pop(call_id, None)


async def _fast_path_events(answer: str) -> AsyncIterator[Any]:
    from maya.contracts import ProviderEvent

    yield ProviderEvent(type="text_delta", data={"text": answer})
    yield ProviderEvent(type="complete", data={"finishReason": "stop"})


async def _superseded_response(
    call_id: str,
    session_id: str,
) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{call_id}"
    created = int(time.time())
    yield _sse_chunk(
        completion_id,
        created,
        "maya-superseded-turn",
        session_id,
        {"role": "assistant"},
        None,
    )
    yield _sse_chunk(
        completion_id,
        created,
        "maya-superseded-turn",
        session_id,
        {},
        "stop",
    )
    yield "data: [DONE]\n\n"


async def _replay_response(
    text: str,
    *,
    session_id: str,
    model: str,
) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{new_id('evi_replay')}"
    created = int(time.time())
    yield _sse_chunk(
        completion_id, created, model, session_id, {"role": "assistant"}, None
    )
    yield _sse_chunk(
        completion_id, created, model, session_id, {"content": text}, None
    )
    yield _sse_chunk(completion_id, created, model, session_id, {}, "stop")
    yield "data: [DONE]\n\n"


def _sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    session_id: str,
    delta: dict[str, Any],
    finish_reason: str | None,
) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "system_fingerprint": session_id,
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def _stream_headers() -> dict[str, str]:
    return {"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"}


app = create_clm_app()
