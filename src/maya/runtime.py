from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from maya.agent import AgentRunner
from maya.app_settings import AppSettingsService
from maya.background import BackgroundWorkService
from maya.capture import FlightRecorder
from maya.cognition import CognitionService
from maya.config import Settings
from maya.context import ContextCompiler
from maya.datasets import DatasetCompiler
from maya.db import Database
from maya.embeddings import EmbeddingService
from maya.finalization import SessionFinalizationService
from maya.graph import MemoryGraphService
from maya.graph_mapper import MemoryGraphMapper
from maya.history import HistoricalArchive
from maya.identity import IdentityService
from maya.intake import MemoryIntakeService
from maya.intake_processor import MemoryIntakeProcessor
from maya.local_voice import LocalVoiceService
from maya.main_prompt import MainPromptService
from maya.maintenance_usage import MaintenanceUsageRecorder
from maya.meditation import MeditationService
from maya.memory import MemoryService
from maya.providers.brain import GLMBrainProvider, build_brain_provider
from maya.providers.deepseek import (
    DeepSeekBackgroundReviewProvider,
    DeepSeekBrainProvider,
    DeepSeekMaintenanceProvider,
)
from maya.providers.speech import build_speech_synthesizer, load_voice_profile
from maya.revisions import RevisionCoordinator
from maya.sessions import SessionService
from maya.temporal import TemporalSessionService
from maya.tools import ToolRegistry, build_maya_tools
from maya.usage import UsageService

MEDITATION_CAPABILITY_ID = "maya.meditation"
MEDITATION_CAPABILITY_VERSION = "1.0.0"
MAINTENANCE_AUTHORITY_VERSION = "1.0.0"


class MaintenanceAuthorityError(RuntimeError):
    """The runtime cannot prove exclusive DeepSeek maintenance authority."""


@dataclass(slots=True)
class Runtime:
    settings: Settings
    database: Database
    usage: UsageService
    maintenance_usage: MaintenanceUsageRecorder
    capture: FlightRecorder
    identity: IdentityService
    memories: MemoryService
    embeddings: EmbeddingService | None
    memory_graph: MemoryGraphService
    graph_mapper: MemoryGraphMapper
    history: HistoricalArchive
    datasets: DatasetCompiler
    sessions: SessionService
    intake: MemoryIntakeService
    intake_processor: MemoryIntakeProcessor
    app_settings: AppSettingsService
    main_prompt: MainPromptService
    context: ContextCompiler
    cognition: CognitionService
    revisions: RevisionCoordinator
    maintenance_provider: DeepSeekMaintenanceProvider
    meditation: MeditationService
    finalizer: SessionFinalizationService
    background: BackgroundWorkService
    temporal: TemporalSessionService
    brain: object
    agent: AgentRunner
    conversation_agents: dict[str, AgentRunner]
    speech_synthesizer: object
    local_voice: object
    voice_profile: dict
    tools: ToolRegistry
    legacy_import: dict | None

    def launch_embedding_preload(self) -> asyncio.Task[dict[str, Any]] | None:
        """Warm this runtime's process-local embedding session off the event loop."""

        if self.embeddings is None:
            return None
        return asyncio.create_task(asyncio.to_thread(self.embeddings.preload))

    def maintenance_authority(self) -> dict[str, Any]:
        """Return a versioned, non-secret proof of maintenance provider wiring."""

        modes = {
            "memoryIntake": "intake",
            "sessionHandoff": "handoff",
            "memoryReview": "memory_review",
            "corpusHygiene": "corpus_hygiene",
            "correction": "correction",
            "graphMapping": "graph_mapping",
            "graphAdjudication": "graph_adjudication",
            "meditation": "meditation",
        }
        if self.settings.brain_mode == "mock":
            return {
                "version": MAINTENANCE_AUTHORITY_VERSION,
                "enforced": False,
                "authorized": True,
                "configured": True,
                "provider": "mock",
                "model": getattr(self.brain, "model", "mock-maya"),
                "violations": [],
                "paths": {
                    name: {
                        "authorized": True,
                        "provider": "mock",
                        "maintenanceMode": mode,
                    }
                    for name, mode in modes.items()
                },
            }

        maintenance = self.maintenance_provider
        adapter = self.background.review_brain
        violations: list[str] = []
        maintenance_valid = isinstance(
            maintenance,
            DeepSeekMaintenanceProvider,
        )
        adapter_valid = isinstance(
            adapter,
            DeepSeekBackgroundReviewProvider,
        )
        adapter_shared = bool(
            adapter_valid
            and adapter.maintenance is maintenance
        )
        if not maintenance_valid:
            violations.append("maintenance_provider_not_deepseek")
        elif not maintenance.configured:
            violations.append("deepseek_maintenance_not_configured")
        if not adapter_valid:
            violations.append("background_adapter_not_deepseek")
        elif not adapter_shared:
            violations.append("background_adapter_uses_different_provider")

        direct_paths = {
            "memoryIntake": self.intake_processor.provider,
            "sessionHandoff": self.finalizer.maintenance_provider,
            "meditation": self.meditation.provider,
        }
        adapter_paths = {
            "memoryReview": self.background.review_brain,
            "corpusHygiene": self.background.brain,
            "correction": self.background.brain,
            "graphMapping": self.graph_mapper.brain,
            "graphAdjudication": self.background.brain,
        }
        paths: dict[str, dict[str, Any]] = {}
        for name, provider in direct_paths.items():
            shared = maintenance_valid and provider is maintenance
            if not shared:
                violations.append(f"{name}_uses_different_provider")
            paths[name] = {
                "authorized": shared,
                "provider": getattr(provider, "provider", provider.__class__.__name__),
                "model": getattr(provider, "model", None),
                "maintenanceMode": modes[name],
                "sharedProvider": shared,
            }
        for name, provider in adapter_paths.items():
            shared = bool(
                adapter_valid
                and provider is adapter
                and adapter_shared
            )
            if not shared:
                violations.append(f"{name}_uses_different_adapter")
            paths[name] = {
                "authorized": shared,
                "provider": getattr(provider, "provider", provider.__class__.__name__),
                "model": getattr(provider, "model", None),
                "maintenanceMode": modes[name],
                "sharedProvider": shared,
            }

        violations = list(dict.fromkeys(violations))
        authorized = not violations
        return {
            "version": MAINTENANCE_AUTHORITY_VERSION,
            "enforced": True,
            "authorized": authorized,
            "configured": bool(
                maintenance_valid and maintenance.configured
            ),
            "provider": (
                maintenance.provider
                if maintenance_valid
                else maintenance.__class__.__name__
            ),
            "model": getattr(maintenance, "model", None),
            "violations": violations,
            "paths": paths,
        }

    def require_maintenance_authority(self) -> dict[str, Any]:
        authority = self.maintenance_authority()
        if not authority["authorized"]:
            detail = ", ".join(authority["violations"]) or "unknown violation"
            raise MaintenanceAuthorityError(
                "DeepSeek maintenance authority is unavailable: " + detail
            )
        return authority

    @classmethod
    def create(cls, settings: Settings) -> Runtime:
        settings.ensure_directories()
        database = Database(settings.database_path)
        database.initialize()
        usage = UsageService(database, settings)
        maintenance_usage = MaintenanceUsageRecorder(database)
        maintenance_provider = DeepSeekMaintenanceProvider(
            settings,
            usage,
            maintenance_usage=maintenance_usage,
        )
        capture = FlightRecorder(
            settings.provider_capture_root,
            enabled=settings.provider_capture_enabled,
        )
        identity = IdentityService(database, settings.identity_schema_path)
        seed = identity.load_seed(settings.identity_seed_path)
        database.seed_identity(seed)
        memories = MemoryService(database)
        embeddings = (
            EmbeddingService(
                database,
                state_dir=settings.state_dir,
                allow_download=settings.memory_embedding_allow_download,
            )
            if settings.memory_embeddings_enabled
            else None
        )
        memories.set_embedding_service(embeddings)
        memory_graph = MemoryGraphService(database)
        legacy_import = None
        history = HistoricalArchive(database)
        sessions = SessionService(database, settings.transcript_default_days)
        intake = MemoryIntakeService(database, memories, settings)
        sessions.set_intake_service(intake)
        intake_processor = MemoryIntakeProcessor(
            settings,
            intake,
            memories,
            maintenance_provider,
        )
        app_settings = AppSettingsService(database, settings)
        main_prompt = MainPromptService(database)
        context = ContextCompiler(
            identity,
            memories,
            sessions,
            main_prompt,
            app_settings,
            settings,
        )
        cognition = CognitionService(settings, database, context, usage=usage)
        revisions = RevisionCoordinator(
            database,
            identity,
            memories,
            sessions,
            main_prompt,
            history,
            app_settings,
        )
        brain = build_brain_provider(settings, usage, capture=capture)
        review_brain = (
            brain
            if settings.brain_mode == "mock"
            else DeepSeekBackgroundReviewProvider(
                settings,
                usage,
                maintenance=maintenance_provider,
                default_mode="graph_mapping",
            )
        )
        graph_mapper = MemoryGraphMapper(
            memories,
            memory_graph,
            review_brain,
            embeddings=embeddings,
        )
        temporal = TemporalSessionService(
            database,
            settings,
            sessions,
            context,
            brain,
            app_settings=app_settings,
            usage=usage,
        )
        meditation = MeditationService(
            database,
            memories,
            identity,
            main_prompt,
            app_settings,
            memory_graph,
            intake,
            maintenance_provider,
        )
        background = BackgroundWorkService(
            database,
            settings,
            memories,
            identity,
            review_brain,
            review_brain=review_brain,
            graph=memory_graph,
            graph_mapper=graph_mapper,
            embeddings=embeddings,
            meditation=meditation,
        )
        finalizer = SessionFinalizationService(
            database,
            sessions,
            intake,
            intake_processor,
            maintenance_provider,
            temporal,
        )
        voice_profile_path = settings.identity_seed_path.parent / "voice-profile.json"
        voice_profile = load_voice_profile(voice_profile_path)
        datasets = DatasetCompiler(database, settings.dataset_export_dir)
        tools = build_maya_tools(
            database=database,
            settings=settings,
            identity=identity,
            memories=memories,
            embeddings=embeddings,
            memory_graph=memory_graph,
            history=history,
            sessions=sessions,
            main_prompt=main_prompt,
            app_settings=app_settings,
            revisions=revisions,
            finalizer=finalizer,
            background=background,
            temporal=temporal,
        )
        deepseek_brain = (
            brain
            if isinstance(brain, DeepSeekBrainProvider)
            else DeepSeekBrainProvider(settings, usage, capture=capture)
        )
        glm_brain = (
            brain
            if isinstance(brain, GLMBrainProvider)
            else GLMBrainProvider(settings, usage)
        )
        deepseek_agent = AgentRunner(
            (
                brain
                if (settings.brain_mode == "mock" or isinstance(brain, DeepSeekBrainProvider))
                else deepseek_brain
            ),
            tools,
            provider_name="deepseek",
        )
        glm_agent = AgentRunner(
            (
                brain
                if (settings.brain_mode == "mock" or isinstance(brain, GLMBrainProvider))
                else glm_brain
            ),
            tools,
            provider_name="glm",
        )
        conversation_agents = {
            "deepseek": deepseek_agent,
            "glm": glm_agent,
        }
        primary_agent = (
            glm_agent if settings.brain_mode == "glm" else deepseek_agent
        )
        speech_synthesizer = build_speech_synthesizer(settings)
        runtime = cls(
            settings=settings,
            database=database,
            usage=usage,
            maintenance_usage=maintenance_usage,
            capture=capture,
            identity=identity,
            memories=memories,
            embeddings=embeddings,
            memory_graph=memory_graph,
            graph_mapper=graph_mapper,
            history=history,
            datasets=datasets,
            sessions=sessions,
            intake=intake,
            intake_processor=intake_processor,
            app_settings=app_settings,
            main_prompt=main_prompt,
            context=context,
            cognition=cognition,
            revisions=revisions,
            maintenance_provider=maintenance_provider,
            meditation=meditation,
            finalizer=finalizer,
            background=background,
            temporal=temporal,
            brain=brain,
            agent=primary_agent,
            conversation_agents=conversation_agents,
            speech_synthesizer=speech_synthesizer,
            local_voice=None,
            voice_profile=voice_profile,
            tools=tools,
            legacy_import=legacy_import,
        )
        runtime.local_voice = LocalVoiceService(runtime)
        runtime.require_maintenance_authority()
        return runtime
