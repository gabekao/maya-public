from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_state_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "MayaPublicDemo"
    return Path.home() / ".maya-public-demo"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="MAYA_PUBLIC_",
        extra="ignore",
    )

    state_dir: Path = Field(default_factory=default_state_dir)
    dashboard_host: Literal["127.0.0.1", "0.0.0.0"] = "127.0.0.1"
    tailscale_serve_url: str | None = None
    zai_api_key: str | None = None
    zai_base_url: str = "https://api.z.ai/api/paas/v4"
    zai_model: str = "glm-5.2"
    zai_web_search_enabled: bool = True
    zai_web_search_engine: str = "search-prime"
    zai_web_search_count: int = Field(default=5, ge=1, le=10)
    zai_web_search_content_size: str = "medium"
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    deepseek_conversation_timeout_seconds: float = Field(
        default=120.0,
        ge=5.0,
        le=600.0,
    )
    deepseek_fast_path_enabled: bool = False
    deepseek_fast_path_timeout_seconds: float = 8.0
    deepseek_temporal_gate_enabled: bool = True
    deepseek_temporal_gate_timeout_seconds: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
    )
    deepseek_background_review_timeout_seconds: float = Field(
        default=120.0,
        ge=5.0,
        le=900.0,
    )
    deepseek_meditation_timeout_seconds: float = Field(
        default=1800.0,
        ge=30.0,
        le=3600.0,
    )
    brain_mode: str = "mock"
    local_voice_enabled: bool = False
    # Retained only so older .env files continue to parse. The legacy
    # DeepSeek-to-Qwen speculative bridge is no longer an active voice path.
    voice_speculative_bridge_enabled: bool = False
    voice_gemma_preamble_enabled: bool = False
    voice_gemma_input_mode: Literal["stable_text", "audio_preview", "endpoint_audio"] = (
        "endpoint_audio"
    )
    voice_gemma_audio_preview_ms: int = Field(
        default=3_000,
        ge=3_000,
        le=3_000,
    )
    voice_gemma_model: Literal["google/gemma-4-12B-it-qat-q4_0-gguf"] = (
        "google/gemma-4-12B-it-qat-q4_0-gguf"
    )
    voice_gemma_model_revision: Literal["29d097773436b69ff9feafd636ab4cf873786537"] = (
        "29d097773436b69ff9feafd636ab4cf873786537"
    )
    voice_gemma_quantization: Literal["Q4_0"] = "Q4_0"
    voice_gemma_context_turns: int = Field(default=8, ge=2, le=8)
    voice_gemma_context_token_ceiling: int = Field(
        default=2_800,
        ge=512,
        le=2_800,
    )
    voice_performed_utterance_enabled: bool = True
    voice_performed_utterance_timeout_ms: int = Field(
        default=2_500,
        ge=100,
        le=10_000,
    )
    voice_deepseek_speculation_enabled: bool = False
    voice_deepseek_speculation_debounce_ms: int = Field(
        default=150,
        ge=0,
        le=1_000,
    )
    voice_deepseek_speculation_min_words: int = Field(
        default=4,
        ge=1,
        le=24,
    )
    voice_deepseek_speculation_min_chars: int = Field(
        default=12,
        ge=1,
        le=256,
    )
    voice_deepseek_speculative_tts_enabled: bool = False
    voice_deepseek_speculative_pcm_max_bytes: int = Field(
        default=4 * 1024 * 1024,
        ge=64 * 1024,
        le=16 * 1024 * 1024,
    )
    voice_streaming_tts_enabled: bool = True
    voice_expressive_timing_enabled: bool = True
    voice_transcript_refinement_enabled: bool = False
    voice_faster_whisper_enabled: bool = True
    voice_faster_whisper_embedded: bool = True
    voice_bridge_ready_deadline_ms: int = Field(default=300, ge=0, le=2000)
    local_voice_sidecar_url: Literal["http://127.0.0.1:8191"] = "http://127.0.0.1:8191"
    local_voice_sidecar_ws_url: Literal["ws://127.0.0.1:8191"] = "ws://127.0.0.1:8191"
    local_voice_default_preset: Literal["responsive", "balanced", "patient"] = "balanced"
    local_voice_model: Literal["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"] = (
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    )
    local_voice_model_revision: Literal["0c0e3051f131929182e2c023b9537f8b1c68adfe"] = (
        "0c0e3051f131929182e2c023b9537f8b1c68adfe"
    )
    local_voice_speaker: Literal["Ryan"] = "Ryan"
    local_voice_language: Literal["English"] = "English"
    local_voice_sample_rate: int = Field(default=24_000, ge=24_000, le=24_000)
    context_window_tokens: int = 1_000_000
    context_input_budget_tokens: int = 256_000
    context_reserved_output_tokens: int = 32_000
    tts_provider: Literal["qwen"] | None = "qwen"
    web_dist: Path = PROJECT_ROOT / "web" / "dist"
    transcript_default_days: int = 90
    background_work_enabled: bool = False
    background_interval_hours: int = Field(default=6, ge=1, le=168)
    background_poll_seconds: int = Field(default=60, ge=5, le=3600)
    background_review_batch_size: int = Field(default=8, ge=1, le=24)
    background_lease_minutes: int = Field(default=360, ge=5, le=720)
    reflection_note_ttl_days: int = Field(default=30, ge=1, le=365)
    memory_intake_enabled: bool = False
    memory_intake_poll_seconds: float = Field(default=2.0, ge=0.5, le=60.0)
    memory_intake_reconcile_seconds: float = Field(
        default=60.0,
        ge=5.0,
        le=3600.0,
    )
    memory_intake_checkpoint_idle_seconds: int = Field(
        default=900,
        ge=60,
        le=86_400,
    )
    memory_intake_checkpoint_max_exchanges: int = Field(
        default=12,
        ge=1,
        le=100,
    )
    memory_intake_checkpoint_create_budget: int = Field(
        default=6,
        ge=1,
        le=50,
    )
    temporal_sessions_enabled: bool = False
    temporal_presence_lease_seconds: int = Field(default=35, ge=15, le=300)
    temporal_scheduler_poll_seconds: float = Field(default=1.0, ge=0.25, le=30)
    temporal_presence_wake_seconds: int = Field(default=2, ge=0, le=60)
    temporal_followup_wake_seconds: int = Field(default=12, ge=1, le=600)
    temporal_gate_wake_threshold: float = Field(default=0.55, ge=0.05, le=0.95)
    temporal_min_wake_seconds: int = Field(default=15, ge=5, le=600)
    temporal_max_wake_seconds: int = Field(default=3600, ge=60, le=86400)
    temporal_max_messages_per_activation: int = Field(default=3, ge=1, le=8)
    temporal_max_agent_turns_per_hour: int = Field(default=12, ge=1, le=120)
    temporal_note_ttl_hours: int = Field(default=24, ge=1, le=720)
    memory_embeddings_enabled: bool = False
    memory_embedding_allow_download: bool = True
    provider_capture_enabled: bool = False
    provider_capture_root: Path = PROJECT_ROOT / ".maya-runtime" / "provider-captures"

    @property
    def database_path(self) -> Path:
        return self.state_dir / "maya.db"

    @property
    def identity_seed_path(self) -> Path:
        return PROJECT_ROOT / "data" / "identity.genesis.json"

    @property
    def identity_schema_path(self) -> Path:
        return PROJECT_ROOT / "schemas" / "identity.schema.json"

    @property
    def legacy_memory_path(self) -> Path:
        return PROJECT_ROOT / "memory logs.json"

    @property
    def dataset_export_dir(self) -> Path:
        return self.state_dir / "exports" / "datasets"

    def ensure_directories(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_export_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
