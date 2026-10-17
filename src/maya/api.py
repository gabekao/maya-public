from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from maya.config import Settings, get_settings
from maya.contracts import (
    BackgroundRunRequest,
    BehavioralExampleRequest,
    ChatRequest,
    ConversationBrainUpdateRequest,
    MainPromptUpdateRequest,
    MeditationDecisionRequest,
    MeditationRunRequest,
    MemoryCreateRequest,
    MemoryGraphEdgeCandidateRequest,
    MemoryGraphEdgeReviewRequest,
    MemoryPurgeRequest,
    MemoryReviewRequest,
    MemoryTrashPurgeRequest,
    ReflectionQueueRequest,
    RevisionRequest,
    SessionDeleteRequest,
    SessionStartRequest,
    SpeechSynthesisRequest,
    TemporalPresenceRequest,
    TranscriptEditRequest,
)
from maya.generation import TextGenerationService
from maya.graph import StaleGraphEdgeReviewError
from maya.providers.speech import SpeechSynthesisError, speech_status
from maya.runtime import (
    MEDITATION_CAPABILITY_ID,
    MEDITATION_CAPABILITY_VERSION,
    Runtime,
)
from maya.sessions import StaleTranscriptRevisionError
from maya.util import new_id, utc_now


def is_same_origin_websocket_request(
    origin: str | None,
    host: str | None,
) -> bool:
    parsed_origin = urlsplit(origin or "")
    return bool(
        origin
        and host
        and parsed_origin.scheme in {"http", "https"}
        and parsed_origin.netloc.casefold() == host.casefold()
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    def launch_generation(app: FastAPI, job_id: str) -> None:
        tasks: dict[str, asyncio.Task[None]] = app.state.generation_tasks
        current = tasks.get(job_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(app.state.generations.run(job_id))
        tasks[job_id] = task

        def remove_completed(completed: asyncio.Task[None]) -> None:
            if tasks.get(job_id) is completed:
                tasks.pop(job_id, None)

        task.add_done_callback(remove_completed)

    def launch_mapping(app: FastAPI, run_id: str) -> None:
        tasks: dict[str, asyncio.Task[None]] = app.state.mapping_tasks
        current = tasks.get(run_id)
        if current is not None and not current.done():
            return
        task = asyncio.create_task(
            app.state.runtime.graph_mapper.execute_run(run_id)
        )
        tasks[run_id] = task

        def remove_completed(completed: asyncio.Task[None]) -> None:
            if tasks.get(run_id) is completed:
                tasks.pop(run_id, None)

        task.add_done_callback(remove_completed)

    def launch_background(app: FastAPI, kind: str) -> str:
        request_id = new_id("background-request")
        tasks: dict[str, asyncio.Task[Any]] = app.state.background_run_tasks
        task = asyncio.create_task(
            app.state.runtime.background.run_kind(kind, force=True)
        )
        tasks[request_id] = task

        def remove_completed(completed: asyncio.Task[Any]) -> None:
            if tasks.get(request_id) is completed:
                tasks.pop(request_id, None)

        task.add_done_callback(remove_completed)
        return request_id

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        startup_at = utc_now()
        app.state.backend_started_at = startup_at
        app.state.runtime = Runtime.create(resolved_settings)
        app.state.temporal_recovery = (
            app.state.runtime.temporal.reconcile_interrupted()
        )
        app.state.embedding_preload_task = (
            app.state.runtime.launch_embedding_preload()
        )
        app.state.local_voice_recovery = (
            app.state.runtime.local_voice.reconcile_interrupted(
                started_before=startup_at,
            )
        )
        app.state.generations = TextGenerationService(app.state.runtime)
        app.state.generation_tasks = {}
        app.state.mapping_recovery = (
            app.state.runtime.graph_mapper.reconcile_interrupted_runs(
                started_before=startup_at,
            )
        )
        app.state.mapping_tasks = {}
        app.state.background_run_tasks = {}
        app.state.intake_task = app.state.runtime.intake_processor.start()
        app.state.finalization_stop = asyncio.Event()
        app.state.finalization_retry_task = asyncio.create_task(
            app.state.runtime.finalizer.scheduler(
                app.state.finalization_stop,
                interval_seconds=resolved_settings.memory_intake_reconcile_seconds,
            ),
            name="maya-session-finalization-recovery",
        )
        for job_id in app.state.generations.recoverable():
            launch_generation(app, job_id)
        app.state.background_stop = asyncio.Event()
        app.state.background_task = asyncio.create_task(
            app.state.runtime.background.scheduler(
                app.state.background_stop
            )
        )
        app.state.temporal_stop = asyncio.Event()
        app.state.temporal_task = asyncio.create_task(
            app.state.runtime.temporal.scheduler(app.state.temporal_stop)
        )
        try:
            yield
        finally:
            app.state.background_stop.set()
            app.state.temporal_stop.set()
            app.state.finalization_stop.set()
            app.state.background_task.cancel()
            app.state.temporal_task.cancel()
            await app.state.runtime.intake_processor.stop()
            tasks = list(app.state.generation_tasks.values())
            mapping_tasks = list(app.state.mapping_tasks.values())
            background_run_tasks = list(
                app.state.background_run_tasks.values()
            )
            embedding_preload_tasks = [
                task
                for task in [app.state.embedding_preload_task]
                if task is not None
            ]
            maintenance_tasks = [
                task
                for task in [app.state.finalization_retry_task]
                if task is not None
            ]
            for task in [
                *embedding_preload_tasks,
                *maintenance_tasks,
                *tasks,
                *mapping_tasks,
                *background_run_tasks,
            ]:
                task.cancel()
            await asyncio.gather(
                app.state.background_task,
                app.state.temporal_task,
                *embedding_preload_tasks,
                *maintenance_tasks,
                *tasks,
                *mapping_tasks,
                *background_run_tasks,
                return_exceptions=True,
            )

    app = FastAPI(
        title="Maya CI",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:8180",
            "http://127.0.0.1:8180",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def runtime(request: Request) -> Runtime:
        return request.app.state.runtime

    def generations(request: Request) -> TextGenerationService:
        return request.app.state.generations

    def meditation_capability(request: Request) -> dict[str, Any]:
        rt = runtime(request)
        authority = rt.maintenance_authority()
        return {
            "id": MEDITATION_CAPABILITY_ID,
            "version": MEDITATION_CAPABILITY_VERSION,
            "available": bool(authority["authorized"]),
            "backendStartedAt": request.app.state.backend_started_at,
            "authority": authority,
        }

    def api_capabilities() -> dict[str, int]:
        return {"meditation": 1}

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        rt = runtime(request)
        return {
            "status": "ok",
            "database": str(rt.database.path),
            "brainConfigured": bool(rt.brain.configured),
            "backendStartedAt": request.app.state.backend_started_at,
            "apiCapabilities": api_capabilities(),
            "meditationCapability": meditation_capability(request),
        }

    @app.get("/api/status")
    async def status(request: Request) -> dict[str, Any]:
        rt = runtime(request)
        identity = rt.identity.active()
        local_voice = await rt.local_voice.status()
        counts = {
            "memories": rt.database.scalar(
                "SELECT COUNT(*) FROM memory_items WHERE lifecycle = 'active'"
            ),
            "sources": rt.database.scalar("SELECT COUNT(*) FROM historical_sources"),
            "revisions": rt.database.scalar("SELECT COUNT(*) FROM revisions"),
            "examples": rt.database.scalar(
                "SELECT COUNT(*) FROM behavioral_examples WHERE lifecycle = 'active'"
            ),
        }
        return {
            "identity": {
                "version": identity["version"],
                "hash": identity["contentHash"],
                "lifecycle": identity["content"]["lifecycle"],
            },
            "brain": {
                "provider": (
                    "mock"
                    if rt.settings.brain_mode == "mock"
                    else getattr(rt.brain, "provider_name", "deepseek")
                ),
                "model": (
                    "mock-maya"
                    if rt.settings.brain_mode == "mock"
                    else getattr(rt.brain, "model", rt.settings.deepseek_model)
                ),
                "configured": bool(rt.brain.configured),
                "fallback": None,
                "thinkingMode": "adaptive",
                "conversationChoices": [
                    {
                        "id": "deepseek",
                        "label": (
                            "Mock · DeepSeek route"
                            if rt.settings.brain_mode == "mock" else "DeepSeek"
                        ),
                        "provider": (
                            "mock"
                            if rt.settings.brain_mode == "mock"
                            else "deepseek"
                        ),
                        "model": (
                            "mock-maya"
                            if rt.settings.brain_mode == "mock"
                            else rt.settings.deepseek_model
                        ),
                        "configured": bool(
                            rt.conversation_agents["deepseek"].brain.configured
                        ),
                        "hostedWebSearch": False,
                    },
                    {
                        "id": "glm",
                        "label": (
                            "Mock · GLM route"
                            if rt.settings.brain_mode == "mock" else "GLM"
                        ),
                        "provider": (
                            "z.ai"
                            if rt.settings.brain_mode != "mock"
                            else "mock"
                        ),
                        "model": (
                            rt.settings.zai_model
                            if rt.settings.brain_mode != "mock"
                            else "mock-maya"
                        ),
                        "configured": bool(
                            rt.conversation_agents["glm"].brain.configured
                        ),
                        "hostedWebSearch": bool(
                            rt.settings.brain_mode != "mock"
                            and rt.settings.zai_web_search_enabled
                        ),
                    },
                ],
                "webSearch": {
                    "enabled": (
                        rt.settings.brain_mode != "mock"
                        and rt.settings.zai_web_search_enabled
                    ),
                    "mode": "explicit_or_freshness_text_v1",
                    "providerHosted": rt.settings.brain_mode != "mock",
                    "textChatOnly": True,
                },
            },
            "cognition": rt.cognition.status(),
            "temporalSessions": {
                "enabled": rt.settings.temporal_sessions_enabled,
                "transport": "text",
                "presenceLeaseSeconds": (
                    rt.settings.temporal_presence_lease_seconds
                ),
                "followupWakeSeconds": (
                    rt.temporal.controls()["followupWakeSeconds"]
                ),
                "attentionGate": rt.temporal.controls(),
                "maxMessagesPerActivation": (
                    rt.settings.temporal_max_messages_per_activation
                ),
                "maxAgentTurnsPerHour": (
                    rt.settings.temporal_max_agent_turns_per_hour
                ),
            },
            "network": {
                "dashboardBinding": rt.settings.dashboard_host,
                "lanAccessible": rt.settings.dashboard_host in {"0.0.0.0", "::"},
                "tailnetAccessible": bool(rt.settings.tailscale_serve_url),
                "tailscaleServeUrl": rt.settings.tailscale_serve_url,
                "voiceSidecarBinding": "127.0.0.1",
            },
            "capture": rt.capture.status(),
            "voice": [
                asdict(item)
                for item in speech_status(rt.settings)
            ],
            "synthesis": {
                "provider": getattr(rt.speech_synthesizer, "name", "disabled"),
                "configured": bool(rt.speech_synthesizer.configured),
                "voiceMode": getattr(
                    rt.speech_synthesizer,
                    "voice_mode",
                    "disabled",
                ),
                "externalDisclosure": None,
                "activeVoiceName": "Ryan",
            },
            "localVoice": local_voice,
            "usage": {
                "currency": "USD",
                "basis": "provider_usage_at_recorded_list_rates",
            },
            "context": rt.context.describe(),
            "counts": counts,
            "toolsEnabled": [tool.model_dump() for tool in rt.tools.enabled()],
            "security": {
                "databaseEncryption": "none_application_level",
                "protectionBoundary": "windows_user_and_filesystem",
                "diskEncryption": "not_verified",
                "warning": (
                    "Maya cannot verify full-disk encryption. Confirm BitLocker or "
                    "equivalent protection for the runtime state drive."
                ),
            },
            "legacyImport": rt.legacy_import,
        }

    @app.get("/api/background")
    async def background_state(request: Request) -> dict[str, Any]:
        rt = runtime(request)
        background = rt.background.status()
        active_run = next(
            (
                run
                for run in background.get("recentRuns") or []
                if run.get("status") == "running"
            ),
            None,
        )
        return {
            **background,
            **rt.meditation.status(),
            "maintenanceSpend": rt.maintenance_usage.summary(
                str(active_run["id"]) if active_run else None
            ),
            "backendStartedAt": request.app.state.backend_started_at,
            "apiCapabilities": api_capabilities(),
            "meditationCapability": meditation_capability(request),
            "queue": rt.background.list_queue(limit=50),
            "notes": rt.background.list_notes(limit=50),
            "recentActionReceipts": rt.tools.recent_action_receipts(limit=100),
        }

    @app.get("/api/meditation")
    async def meditation_state(request: Request) -> dict[str, Any]:
        rt = runtime(request)
        background = rt.background.status()
        active_run = next(
            (
                run
                for run in background.get("recentRuns") or []
                if run.get("status") == "running"
            ),
            None,
        )
        return {
            **background,
            **rt.meditation.status(),
            "maintenanceSpend": rt.maintenance_usage.summary(
                str(active_run["id"]) if active_run else None
            ),
            "backendStartedAt": request.app.state.backend_started_at,
            "apiCapabilities": api_capabilities(),
            "meditationCapability": meditation_capability(request),
            "queue": rt.background.list_queue(limit=50),
            "notes": rt.background.list_notes(limit=50),
            "recentActionReceipts": rt.tools.recent_action_receipts(limit=100),
        }

    @app.post("/api/meditation/run")
    async def run_meditation(
        body: MeditationRunRequest,
        request: Request,
    ) -> Response:
        del body
        rt = runtime(request)
        capability = meditation_capability(request)
        if not capability["authority"]["authorized"]:
            return JSONResponse(
                content={
                    "status": "maintenance_authority_unavailable",
                    "accepted": False,
                    "meditationCapability": capability,
                },
                status_code=503,
            )
        active_run = next(
            (
                run
                for run in rt.background.list_runs(limit=8)
                if run.get("status") == "running"
            ),
            None,
        )
        active_tasks = [
            task
            for task in request.app.state.background_run_tasks.values()
            if not task.done()
        ]
        if active_run is not None or active_tasks:
            return JSONResponse(
                content={
                    "status": "already_running",
                    "accepted": False,
                    "activeRun": active_run,
                },
                status_code=202,
            )
        request_id = launch_background(request.app, "all")
        await asyncio.sleep(0)
        return JSONResponse(
            content={
                "status": "accepted",
                "accepted": True,
                "requestId": request_id,
                "mode": "full",
                "statusUrl": "/api/meditation",
                "capabilityVersion": capability["version"],
                "backendStartedAt": capability["backendStartedAt"],
            },
            status_code=202,
        )

    @app.post("/api/meditation/focus")
    async def queue_meditation_focus(
        body: ReflectionQueueRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).background.queue_reflection(
                question=body.question,
                rationale=body.rationale,
                source_refs=body.source_refs,
                priority=body.priority,
                created_by="lead_architect",
            )
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/meditation/review-items/{item_id}/decision")
    async def decide_meditation_review_item(
        item_id: str,
        body: MeditationDecisionRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).meditation.decide(
                item_id,
                decision=body.decision,
                rationale=body.rationale,
            )
        except KeyError as error:
            raise HTTPException(404, "Meditation review item not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/background/run")
    async def run_background(
        body: BackgroundRunRequest,
        request: Request,
    ) -> Response:
        rt = runtime(request)
        capability = meditation_capability(request)
        if not capability["authority"]["authorized"]:
            return JSONResponse(
                content={
                    "status": "maintenance_authority_unavailable",
                    "accepted": False,
                    "meditationCapability": capability,
                },
                status_code=503,
            )
        active_run = next(
            (
                run
                for run in rt.background.list_runs(limit=8)
                if run.get("status") == "running"
            ),
            None,
        )
        active_tasks = [
            task
            for task in request.app.state.background_run_tasks.values()
            if not task.done()
        ]
        if active_run is not None or active_tasks:
            active_summary = (
                {
                    "id": active_run.get("id"),
                    "kind": active_run.get("kind"),
                    "status": active_run.get("status"),
                    "phase": (
                        active_run.get("result", {}).get("phase")
                        if isinstance(active_run.get("result"), dict)
                        else None
                    ),
                    "updatedAt": active_run.get("updatedAt"),
                }
                if active_run is not None
                else None
            )
            return JSONResponse(
                content={
                    "status": "already_running",
                    "accepted": False,
                    "activeRun": active_summary,
                },
                status_code=202,
            )
        request_id = launch_background(request.app, body.kind)
        # Give the durable worker one scheduling turn to claim and persist its
        # first phase before the client's immediate follow-up status request.
        await asyncio.sleep(0)
        return JSONResponse(
            content={
                "status": "accepted",
                "accepted": True,
                "requestId": request_id,
                "kind": body.kind,
                "statusUrl": "/api/background",
                "capabilityVersion": capability["version"],
                "backendStartedAt": capability["backendStartedAt"],
            },
            status_code=202,
        )

    @app.post("/api/background/focus")
    async def queue_background_focus(
        body: ReflectionQueueRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).background.queue_reflection(
                question=body.question,
                rationale=body.rationale,
                source_refs=body.source_refs,
                priority=body.priority,
                created_by="lead_architect",
            )
        except (KeyError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/action-receipts")
    async def list_action_receipts(
        request: Request,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        rt = runtime(request)
        if session_id:
            return rt.tools.action_receipts(session_id, limit=limit)
        return rt.tools.recent_action_receipts(limit=limit)

    @app.get("/api/sessions")
    async def list_sessions(request: Request, limit: int = 100) -> list[dict[str, Any]]:
        rt = runtime(request)
        sessions = rt.sessions.list(limit)
        spend = rt.usage.summaries([str(session["id"]) for session in sessions])
        return [
            {**session, "spend": spend[str(session["id"])]}
            for session in sessions
        ]

    @app.post("/api/sessions")
    async def start_session(
        request: Request,
        body: SessionStartRequest | None = None,
    ) -> dict[str, Any]:
        rt = runtime(request)
        activated = rt.revisions.activate_pending()
        identity = rt.identity.active()
        continued_from = body.continued_from_session_id if body else None
        conversation_brain = (
            body.conversation_brain
            if body and body.conversation_brain
            else (
                rt.settings.brain_mode
                if rt.settings.brain_mode in {"deepseek", "glm"}
                else "deepseek"
            )
        )
        if continued_from:
            parent = rt.sessions.get(continued_from)
            if parent is None or parent["deletedAt"] is not None:
                raise HTTPException(404, "Conversation to continue was not found")
            if parent["status"] != "closed":
                raise HTTPException(409, "Active conversations should be resumed directly")
        session = rt.sessions.start(
            identity["contentHash"],
            continued_from_session_id=continued_from,
            conversation_brain=conversation_brain,
        )
        meditation_followup = (
            rt.meditation.attach_next_followup(str(session["id"]))
            if continued_from is None
            else None
        )
        return {
            **session,
            "activatedRevisions": activated,
            "meditationFollowup": meditation_followup,
        }

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, request: Request) -> dict[str, Any]:
        rt = runtime(request)
        session = rt.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        if session["deletedAt"] is not None:
            raise HTTPException(410, "Conversation transcript was deleted")
        return {
            **session,
            "turns": rt.sessions.turns(session_id),
            "contextTurns": rt.sessions.context_turns(session_id),
            "contextUsage": rt.context.session_usage(session_id),
            "activeGeneration": generations(request).active_for_session(session_id),
            "temporal": rt.temporal.status(session_id),
            "spend": rt.usage.summary(session_id),
        }

    @app.put("/api/sessions/{session_id}/conversation-brain")
    async def update_conversation_brain(
        session_id: str,
        body: ConversationBrainUpdateRequest,
        request: Request,
    ) -> dict[str, Any]:
        if generations(request).active_for_session(session_id) is not None:
            raise HTTPException(
                409,
                "Wait for or stop the response before switching models",
            )
        try:
            return runtime(request).sessions.set_conversation_brain(
                session_id,
                body.conversation_brain,
            )
        except KeyError as error:
            raise HTTPException(404, "Active session not found") from error

    @app.patch("/api/sessions/{session_id}/turns/{turn_id}/transcript")
    async def edit_voice_transcript(
        session_id: str,
        turn_id: str,
        body: TranscriptEditRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).sessions.edit_voice_transcript(
                session_id,
                turn_id,
                content=body.content,
                base_revision_id=body.base_revision_id,
            )
        except StaleTranscriptRevisionError as error:
            raise HTTPException(
                409,
                "The transcript changed while it was being edited; refresh and retry.",
            ) from error
        except KeyError as error:
            raise HTTPException(
                404,
                "Editable active-session voice turn not found",
            ) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/sessions/{session_id}/presence")
    async def update_temporal_presence(
        session_id: str,
        body: TemporalPresenceRequest,
        request: Request,
    ) -> dict[str, Any]:
        rt = runtime(request)
        try:
            temporal = rt.temporal.set_presence(
                session_id,
                active=body.active,
            )
        except KeyError as error:
            raise HTTPException(404, "Active session not found") from error
        turns = [
            turn
            for turn in rt.sessions.turns(session_id)
            if int(turn["ordinal"]) > body.after_ordinal
        ]
        return {
            "temporal": temporal,
            "turns": turns,
            "latestOrdinal": (
                max(
                    [body.after_ordinal, *[int(turn["ordinal"]) for turn in turns]]
                )
            ),
        }

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        body: SessionDeleteRequest,
        request: Request,
    ) -> dict[str, Any]:
        if body.confirm_session_id != session_id:
            raise HTTPException(422, "Delete confirmation did not match the session ID")
        try:
            purged_turns = runtime(request).sessions.delete_transcript(session_id)
        except KeyError as error:
            raise HTTPException(404, "Conversation not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"deleted": True, "purgedTurns": purged_turns}

    @app.post("/api/sessions/{session_id}/close")
    async def close_session(session_id: str, request: Request) -> dict[str, Any]:
        rt = runtime(request)
        if generations(request).active_for_session(session_id) is not None:
            raise HTTPException(409, "Wait for or stop the response before closing")
        try:
            return await rt.finalizer.finalize(session_id)
        except KeyError as error:
            raise HTTPException(404, "Conversation not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/chat/stream")
    async def chat_stream(
        body: ChatRequest,
        request: Request,
    ) -> StreamingResponse:
        try:
            job = generations(request).create(body.session_id, body.message)
        except KeyError as error:
            raise HTTPException(404, "Active session not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        launch_generation(request.app, job["id"])

        return StreamingResponse(
            generations(request).events(job["id"]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/chat/jobs/{job_id}/stream")
    async def resume_chat_stream(job_id: str, request: Request) -> StreamingResponse:
        try:
            generations(request).get(job_id)
        except KeyError as error:
            raise HTTPException(404, "Generation job not found") from error
        launch_generation(request.app, job_id)
        return StreamingResponse(
            generations(request).events(job_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/jobs/{job_id}/cancel")
    async def cancel_chat_generation(job_id: str, request: Request) -> dict[str, Any]:
        try:
            return generations(request).cancel(job_id)
        except KeyError as error:
            raise HTTPException(404, "Active generation job not found") from error

    @app.patch("/api/turns/{turn_id}/delivery")
    async def update_delivery(
        turn_id: str,
        body: dict[str, Any],
        request: Request,
    ) -> dict[str, bool]:
        rt = runtime(request)
        try:
            rt.sessions.update_delivery(
                turn_id,
                delivery_state=str(body.get("deliveryState", "interrupted")),
                heard_through=int(body.get("heardThrough", 0)),
            )
        except KeyError as error:
            raise HTTPException(404, "Assistant turn not found") from error
        return {"updated": True}

    @app.get("/api/identity")
    async def get_identity(request: Request) -> dict[str, Any]:
        return runtime(request).identity.active()

    @app.get("/api/main-prompt")
    async def get_main_prompt(request: Request) -> dict[str, Any]:
        return runtime(request).main_prompt.active()

    @app.get("/api/main-prompt/versions")
    async def list_main_prompt_versions(request: Request) -> list[dict[str, Any]]:
        return runtime(request).main_prompt.list()

    @app.put("/api/main-prompt")
    async def update_main_prompt(
        body: MainPromptUpdateRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).main_prompt.update(
                body.content,
                created_by="lead_architect",
                rationale=body.rationale,
                source_ref="local-control-plane",
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/providers/deepseek/balance")
    async def deepseek_balance(request: Request) -> dict[str, Any]:
        from maya.providers.deepseek_balance import DeepSeekBalanceClient

        client = DeepSeekBalanceClient(runtime(request).settings)
        return await client.fetch()

    @app.get("/api/voice/status")
    async def local_voice_status(request: Request) -> dict[str, Any]:
        return await runtime(request).local_voice.status()

    @app.websocket("/api/voice/local")
    async def local_voice_socket(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        host = websocket.headers.get("host")
        if not is_same_origin_websocket_request(origin, host):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        rt = websocket.app.state.runtime
        await rt.local_voice.serve(
            websocket,
            websocket.app.state.generations,
        )

    @app.post("/api/voice/synthesize")
    async def synthesize_speech(
        body: SpeechSynthesisRequest,
        request: Request,
    ) -> Response:
        rt = runtime(request)
        session = rt.sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        turn = next(
            (
                item
                for item in rt.sessions.turns(body.session_id)
                if item["id"] == body.turn_id and item["role"] == "assistant"
            ),
            None,
        )
        if turn is None:
            raise HTTPException(404, "Assistant turn not found in session")
        if not rt.speech_synthesizer.configured:
            raise HTTPException(422, "Local Qwen synthesis is not configured")
        try:
            audio = await rt.speech_synthesizer.synthesize(
                turn["content"],
                rt.voice_profile,
                delivery_plan=turn.get("deliveryPlan"),
            )
        except SpeechSynthesisError as error:
            raise HTTPException(422, str(error)) from error
        return Response(
            content=audio.content,
            media_type=audio.media_type,
            headers={
                "Cache-Control": "no-store",
                "X-Maya-Speech-Provider": audio.provider,
                "X-Maya-Voice-Mode": audio.voice_mode,
            },
        )

    @app.get("/api/memories")
    async def list_memories(
        request: Request,
        lifecycle: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        service = runtime(request).memories
        return service.search(query) if query else service.list(lifecycle)

    @app.get("/api/memory-graph")
    async def memory_graph(
        request: Request,
        query: str | None = None,
        root_id: str | None = None,
        depth: int = 1,
        include_inactive: bool = False,
        include_isolated: bool = True,
        limit: int = 250,
    ) -> dict[str, Any]:
        try:
            return runtime(request).memory_graph.snapshot(
                query=query,
                root_id=root_id,
                depth=depth,
                include_inactive=include_inactive,
                include_isolated=include_isolated,
                limit=limit,
            )
        except KeyError as error:
            raise HTTPException(404, "Memory graph node not found") from error

    @app.get("/api/memory-graph/neighborhood/{node_id}")
    async def memory_graph_neighborhood(
        node_id: str,
        request: Request,
        depth: int = 1,
        include_inactive: bool = False,
        limit: int = 250,
    ) -> dict[str, Any]:
        try:
            return runtime(request).memory_graph.neighborhood(
                node_id,
                depth=depth,
                include_inactive=include_inactive,
                limit=limit,
            )
        except KeyError as error:
            raise HTTPException(404, "Memory graph node not found") from error

    @app.post("/api/memory-graph/map")
    async def map_memory_graph(request: Request) -> Response:
        rt = runtime(request)
        if not rt.brain.configured:
            raise HTTPException(
                503,
                "The configured brain provider is required to map memory relations.",
            )
        run = rt.graph_mapper.queue_manual_run()
        launch_mapping(request.app, str(run["id"]))
        return JSONResponse(content=run, status_code=202)

    @app.get("/api/memory-graph/map-runs")
    async def memory_graph_mapping_runs(
        request: Request,
        limit: int = 12,
    ) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(422, "limit must be between 1 and 100")
        return {"runs": runtime(request).graph_mapper.list_runs(limit=limit)}

    @app.get("/api/memory-graph/map-runs/{run_id}")
    async def memory_graph_mapping_run(
        run_id: str,
        request: Request,
    ) -> dict[str, Any]:
        run = runtime(request).graph_mapper.get_run(run_id)
        if run is None:
            raise HTTPException(404, "Memory graph mapping run not found")
        return run

    @app.post("/api/memory-graph/edges")
    async def create_memory_graph_edge(
        body: MemoryGraphEdgeCandidateRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).memory_graph.create_edge_candidate(
                source_node_id=body.source_node_id,
                target_node_id=body.target_node_id,
                relation_type=body.relation_type,
                rationale=body.rationale,
                confidence=body.confidence,
                source_refs=body.source_refs,
            )
        except KeyError as error:
            raise HTTPException(404, "Memory graph endpoint node not found") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/memory-graph/edges/{edge_id}/review")
    async def review_memory_graph_edge(
        edge_id: str,
        body: MemoryGraphEdgeReviewRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).memory_graph.review_edge(
                edge_id,
                review_state=body.review_state,
                rationale=body.rationale,
                expected_version_id=body.edge_version_id,
            )
        except KeyError as error:
            raise HTTPException(404, "Memory graph edge not found") from error
        except StaleGraphEdgeReviewError as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/memories")
    async def create_memory(
        body: MemoryCreateRequest,
        request: Request,
    ) -> dict[str, str]:
        memory_id = runtime(request).memories.create(**body.model_dump())
        return {"memoryId": memory_id}

    @app.post("/api/memories/{memory_id}/soft-delete")
    async def soft_delete_memory(memory_id: str, request: Request) -> dict[str, bool]:
        try:
            runtime(request).memories.soft_delete(memory_id)
        except KeyError as error:
            raise HTTPException(404, "Memory not found") from error
        return {"softDeleted": True}

    @app.post("/api/memories/{memory_id}/restore")
    async def restore_memory(memory_id: str, request: Request) -> dict[str, bool]:
        try:
            runtime(request).memories.restore(memory_id)
        except KeyError as error:
            raise HTTPException(404, "Soft-deleted memory not found") from error
        return {"restored": True}

    @app.post("/api/memories/{memory_id}/review")
    async def review_memory(
        memory_id: str,
        body: MemoryReviewRequest,
        request: Request,
    ) -> dict[str, Any]:
        try:
            return runtime(request).memories.review(
                memory_id,
                review_state=body.review_state,
                rationale=body.rationale,
                reviewed_by="lead_architect",
                source_ref="local-control-plane",
                expected_version_id=body.memory_version_id,
            )
        except KeyError as error:
            raise HTTPException(404, "Memory not found") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.delete("/api/memories/{memory_id}")
    async def purge_memory(
        memory_id: str,
        body: MemoryPurgeRequest,
        request: Request,
    ) -> dict[str, bool]:
        if body.confirm_memory_id != memory_id:
            raise HTTPException(422, "Purge confirmation did not match the memory ID")
        try:
            runtime(request).memories.purge(memory_id)
        except KeyError as error:
            raise HTTPException(404, "Soft-deleted memory not found") from error
        return {"purged": True}

    @app.delete("/api/memory-trash")
    async def purge_memory_trash(
        body: MemoryTrashPurgeRequest,
        request: Request,
    ) -> dict[str, Any]:
        return {
            "purged": runtime(request).memories.purge_all_soft_deleted(
                actor="lead_architect"
            )
        }

    @app.get("/api/history")
    async def list_history(request: Request) -> list[dict[str, Any]]:
        return runtime(request).history.list()

    @app.get("/api/history/{source_id}/segments")
    async def history_segments(source_id: str, request: Request) -> list[dict[str, Any]]:
        return runtime(request).history.segments(source_id)

    @app.post("/api/history/import")
    async def import_history(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str | None, Form()] = None,
        participants: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        content = await file.read()
        parsed_participants = [
            participant.strip()
            for participant in (participants or "").split(",")
            if participant.strip()
        ]
        try:
            return runtime(request).history.import_bytes(
                file_name=file.filename or "historical-source.txt",
                content=content,
                title=title,
                participants=parsed_participants,
            )
        except (ValueError, json.JSONDecodeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/history/{source_id}/soft-delete")
    async def soft_delete_history(source_id: str, request: Request) -> dict[str, bool]:
        try:
            runtime(request).history.set_lifecycle(source_id, "soft_deleted")
        except KeyError as error:
            raise HTTPException(404, "Historical source not found") from error
        return {"softDeleted": True}

    @app.post("/api/history/{source_id}/restore")
    async def restore_history(source_id: str, request: Request) -> dict[str, bool]:
        try:
            runtime(request).history.set_lifecycle(source_id, "quarantined")
        except KeyError as error:
            raise HTTPException(404, "Historical source not found") from error
        return {"restored": True}

    @app.delete("/api/history/{source_id}")
    async def purge_history(source_id: str, request: Request) -> dict[str, Any]:
        try:
            dependent = runtime(request).history.purge(source_id)
        except KeyError as error:
            raise HTTPException(404, "Historical source not found") from error
        return {"purged": True, "memoriesRequiringReview": dependent}

    @app.get("/api/revisions")
    async def list_revisions(request: Request) -> list[dict[str, Any]]:
        return runtime(request).revisions.list()

    @app.post("/api/revisions")
    async def propose_revision(
        body: RevisionRequest,
        request: Request,
    ) -> dict[str, Any]:
        session = runtime(request).sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        return runtime(request).revisions.propose(
            session_id=body.session_id,
            kind=body.kind,
            patch=body.patch,
            rationale=body.rationale,
            source_refs=body.source_refs,
        )

    @app.post("/api/revisions/{revision_id}/rollback")
    async def rollback_revision(revision_id: str, request: Request) -> dict[str, bool]:
        try:
            runtime(request).revisions.rollback(revision_id)
        except KeyError as error:
            raise HTTPException(404, "Active revision not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"rolledBack": True}

    @app.get("/api/examples")
    async def list_examples(request: Request) -> list[dict[str, Any]]:
        return runtime(request).datasets.list_examples()

    @app.post("/api/examples")
    async def add_example(
        body: BehavioralExampleRequest,
        request: Request,
    ) -> dict[str, str]:
        identity = runtime(request).identity.active()
        try:
            example_id = runtime(request).datasets.add_example(
                **body.model_dump(),
                identity_version=identity["version"],
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"exampleId": example_id}

    @app.post("/api/datasets/export/{version}")
    async def export_dataset(version: str, request: Request) -> dict[str, Any]:
        try:
            return runtime(request).datasets.export(version)
        except FileExistsError as error:
            raise HTTPException(409, "Dataset version already exists") from error

    @app.post("/api/maintenance/expire-transcripts")
    async def expire_transcripts(request: Request) -> dict[str, int]:
        return {"expired": runtime(request).sessions.expire_transcripts()}

    def api_not_found(path: str) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "detail": "API endpoint not found",
                "path": f"/api/{path}" if path else "/api",
            },
        )

    api_fallback_methods = [
        "GET",
        "HEAD",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ]

    @app.api_route("/api", methods=api_fallback_methods)
    async def unknown_api_root() -> JSONResponse:
        return api_not_found("")

    @app.api_route("/api/{path:path}", methods=api_fallback_methods)
    async def unknown_api(path: str) -> JSONResponse:
        return api_not_found(path)

    web_dist = Path(resolved_settings.web_dist)
    if web_dist.exists():
        assets = web_dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{path:path}")
        async def web_app(path: str) -> FileResponse:
            requested = web_dist / path
            if path and requested.exists() and requested.is_file():
                return FileResponse(requested)
            return FileResponse(web_dist / "index.html")

    return app


app = create_app()
