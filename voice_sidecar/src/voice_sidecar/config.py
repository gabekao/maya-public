from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MODEL_REVISION = "0c0e3051f131929182e2c023b9537f8b1c68adfe"
DEFAULT_VOICE = "Ryan"
DEFAULT_LANGUAGE = "English"
GEMMA_MODEL_ID = "google/gemma-4-12B-it-qat-q4_0-gguf"
GEMMA_MODEL_REVISION = "29d097773436b69ff9feafd636ab4cf873786537"
GEMMA_MODEL_FILENAME = "gemma-4-12b-it-qat-q4_0.gguf"
GEMMA_MODEL_SIZE = 6_975_879_296
GEMMA_MODEL_SHA256 = "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b"
GEMMA_MMPROJ_FILENAME = "mmproj-gemma-4-12b-it-qat-q4_0.gguf"
GEMMA_MMPROJ_SIZE = 175_115_616
GEMMA_MMPROJ_SHA256 = "cb018338a7538a9814d994bfe54644c71eb7ed54e31eae2f721e45fd3c260da7"
GEMMA_QUANTIZATION = "Q4_0"
GEMMA_RUNTIME_MANAGED_LOCAL = "managed-local"
GEMMA_RUNTIME_EXTERNAL = "external"
GEMMA_RUNTIME_DISABLED = "disabled"
GEMMA_RUNTIME_MODES = frozenset(
    {
        GEMMA_RUNTIME_DISABLED,
        GEMMA_RUNTIME_MANAGED_LOCAL,
        GEMMA_RUNTIME_EXTERNAL,
    }
)
LLAMA_CPP_RELEASE = "b10280"
LLAMA_CPP_COMMIT = "61881b1f7f0b13d9e46d561fc25afcd6bbaec479"
TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION = "1.2.1"
TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION = "4.8.1"
TRANSCRIPT_SUPERVISOR_MODEL_ID = "dropbox-dash/faster-whisper-large-v3-turbo"
TRANSCRIPT_SUPERVISOR_MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE = "int8"
TRANSCRIPT_PRIMARY_COMPUTE_TYPE = "int8_float16"
TRANSCRIPT_PRIMARY_HTTP_URL = "http://127.0.0.1:18195"
TRANSCRIPT_PRIMARY_TIMEOUT_SECONDS = 30.0


def _require_loopback_host(host: str, label: str) -> str:
    normalized = host.strip().strip("[]")
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError as exc:
        raise ValueError(
            f"{label} must be an IP loopback address, got {host!r}"
        ) from exc
    if not address.is_loopback:
        raise ValueError(f"{label} must be loopback-only, got {host!r}")
    return host


def _require_loopback_url(
    value: str,
    label: str,
    schemes: set[str],
    *,
    required_path: str | None = None,
) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in schemes:
        allowed = ", ".join(sorted(schemes))
        raise ValueError(f"{label} must use one of {allowed}, got {value!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"{label} must not contain credentials")
    if parsed.hostname is None:
        raise ValueError(f"{label} must contain a host")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain a query or fragment")
    if required_path is not None and parsed.path.rstrip("/") != required_path:
        raise ValueError(f"{label} path must be {required_path or '/'}")
    _require_loopback_host(parsed.hostname, label)
    return value.rstrip("/")


def _require_loopback_origin_host(host: str) -> None:
    if host.casefold() == "localhost":
        return
    _require_loopback_host(host, "MAYA_PUBLIC_VOICE_ALLOWED_ORIGINS")


def _env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not 1 <= value <= 65535:
        raise ValueError(f"{name} must be between 1 and 65535")
    return value


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True, slots=True)
class Settings:
    host: str
    port: int
    vllm_http_url: str
    vllm_ws_url: str
    gemma_runtime_mode: str
    gemma_http_url: str
    model_id: str
    model_revision: str
    model_path: Path
    gemma_model_id: str
    gemma_model_revision: str
    gemma_model_path: Path
    gemma_mmproj_path: Path
    voice: str
    language: str
    state_root: Path
    input_models_manifest: Path
    max_turn_seconds: int
    allowed_origins: tuple[str, ...]
    started_at_epoch: int = 0
    faster_whisper_http_url: str = TRANSCRIPT_PRIMARY_HTTP_URL
    faster_whisper_timeout_seconds: float = TRANSCRIPT_PRIMARY_TIMEOUT_SECONDS
    faster_whisper_enabled: bool = True
    faster_whisper_embedded: bool = True
    gemma_transcription_enabled: bool = False
    transcript_refinement_enabled: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        host = _require_loopback_host(
            os.getenv("MAYA_PUBLIC_VOICE_HOST", "127.0.0.1"),
            "MAYA_PUBLIC_VOICE_HOST",
        )
        state_root = Path(
            os.getenv(
                "MAYA_PUBLIC_VOICE_STATE_ROOT",
                str(Path.home() / ".local" / "share" / "maya-public-voice-sidecar"),
            )
        ).expanduser()
        model_path_value = os.getenv("MAYA_PUBLIC_VOICE_MODEL_PATH")
        if not model_path_value:
            model_path_value = str(
                state_root
                / "models"
                / "qwen3-tts-12hz-1.7b-customvoice"
                / MODEL_REVISION
            )
        model_path = Path(model_path_value).expanduser()
        gemma_model_root = (
            state_root
            / "models"
            / "gemma-4-12b-official-qat-q4_0"
            / GEMMA_MODEL_REVISION
        )
        gemma_model_path = Path(
            os.getenv(
                "MAYA_PUBLIC_VOICE_GEMMA_MODEL_PATH",
                str(gemma_model_root / GEMMA_MODEL_FILENAME),
            )
        ).expanduser()
        gemma_mmproj_path = Path(
            os.getenv(
                "MAYA_PUBLIC_VOICE_GEMMA_MMPROJ_PATH",
                str(gemma_model_root / GEMMA_MMPROJ_FILENAME),
            )
        ).expanduser()
        max_turn_seconds = int(os.getenv("MAYA_PUBLIC_VOICE_MAX_TURN_SECONDS", "240"))
        if not 1 <= max_turn_seconds <= 300:
            raise ValueError("MAYA_PUBLIC_VOICE_MAX_TURN_SECONDS must be from 1 to 300")

        model_id = os.getenv("MAYA_PUBLIC_VOICE_MODEL_ID", MODEL_ID)
        model_revision = os.getenv("MAYA_PUBLIC_VOICE_MODEL_REVISION", MODEL_REVISION)
        if model_id != MODEL_ID:
            raise ValueError(f"MAYA_PUBLIC_VOICE_MODEL_ID must remain pinned to {MODEL_ID}")
        if model_revision != MODEL_REVISION:
            raise ValueError(
                f"MAYA_PUBLIC_VOICE_MODEL_REVISION must remain pinned to {MODEL_REVISION}"
            )
        gemma_model_id = os.getenv("MAYA_PUBLIC_VOICE_GEMMA_MODEL_ID", GEMMA_MODEL_ID)
        gemma_model_revision = os.getenv(
            "MAYA_PUBLIC_VOICE_GEMMA_MODEL_REVISION",
            GEMMA_MODEL_REVISION,
        )
        gemma_runtime_mode = os.getenv(
            "MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE",
            GEMMA_RUNTIME_EXTERNAL,
        )
        if gemma_runtime_mode not in GEMMA_RUNTIME_MODES:
            allowed = ", ".join(sorted(GEMMA_RUNTIME_MODES))
            raise ValueError(f"MAYA_PUBLIC_VOICE_GEMMA_RUNTIME_MODE must be one of {allowed}")
        if gemma_model_id != GEMMA_MODEL_ID:
            raise ValueError(
                f"MAYA_PUBLIC_VOICE_GEMMA_MODEL_ID must remain pinned to {GEMMA_MODEL_ID}"
            )
        if gemma_model_revision != GEMMA_MODEL_REVISION:
            raise ValueError(
                f"MAYA_PUBLIC_VOICE_GEMMA_MODEL_REVISION must remain pinned to {GEMMA_MODEL_REVISION}"
            )

        voice = os.getenv("MAYA_PUBLIC_VOICE_DEFAULT_VOICE", DEFAULT_VOICE)
        language = os.getenv("MAYA_PUBLIC_VOICE_DEFAULT_LANGUAGE", DEFAULT_LANGUAGE)
        if voice != DEFAULT_VOICE:
            raise ValueError(f"MAYA_PUBLIC_VOICE_DEFAULT_VOICE must be {DEFAULT_VOICE}")
        if language != DEFAULT_LANGUAGE:
            raise ValueError(f"MAYA_PUBLIC_VOICE_DEFAULT_LANGUAGE must be {DEFAULT_LANGUAGE}")

        origin_values = tuple(
            value.strip().rstrip("/")
            for value in os.getenv(
                "MAYA_PUBLIC_VOICE_ALLOWED_ORIGINS",
                "http://127.0.0.1:5174,http://localhost:5174,"
                "http://127.0.0.1:8180,http://localhost:8180",
            ).split(",")
            if value.strip()
        )
        if not origin_values:
            raise ValueError("MAYA_PUBLIC_VOICE_ALLOWED_ORIGINS must not be empty")
        for origin in origin_values:
            parsed_origin = urlparse(origin)
            if (
                parsed_origin.scheme not in {"http", "https"}
                or parsed_origin.hostname is None
                or parsed_origin.path not in {"", "/"}
                or parsed_origin.params
                or parsed_origin.query
                or parsed_origin.fragment
            ):
                raise ValueError(
                    "MAYA_PUBLIC_VOICE_ALLOWED_ORIGINS entries must be HTTP origins"
                )
            _require_loopback_origin_host(parsed_origin.hostname)

        faster_whisper_enabled = _env_bool(
            "MAYA_PUBLIC_VOICE_FASTER_WHISPER_ENABLED",
            True,
        )
        faster_whisper_embedded = _env_bool(
            "MAYA_PUBLIC_VOICE_FASTER_WHISPER_EMBEDDED",
            True,
        )
        transcript_refinement_enabled = _env_bool(
            "MAYA_PUBLIC_VOICE_TRANSCRIPT_REFINEMENT_ENABLED",
            False,
        )
        gemma_transcription_enabled = _env_bool(
            "MAYA_PUBLIC_VOICE_GEMMA_TRANSCRIPTION_ENABLED",
            False,
        )
        if faster_whisper_enabled:
            faster_whisper_http_url = _require_loopback_url(
                os.getenv(
                    "MAYA_PUBLIC_VOICE_FASTER_WHISPER_HTTP",
                    TRANSCRIPT_PRIMARY_HTTP_URL,
                ),
                "MAYA_PUBLIC_VOICE_FASTER_WHISPER_HTTP",
                {"http"},
                required_path="",
            )
            faster_whisper_timeout_seconds = _env_float(
                "MAYA_PUBLIC_VOICE_FASTER_WHISPER_TIMEOUT_SECONDS",
                TRANSCRIPT_PRIMARY_TIMEOUT_SECONDS,
                minimum=0.25,
                maximum=30.0,
            )
        else:
            faster_whisper_http_url = TRANSCRIPT_PRIMARY_HTTP_URL
            faster_whisper_timeout_seconds = TRANSCRIPT_PRIMARY_TIMEOUT_SECONDS

        return cls(
            host=host,
            port=_env_int("MAYA_PUBLIC_VOICE_PORT", 8191),
            vllm_http_url=_require_loopback_url(
                os.getenv("MAYA_PUBLIC_VOICE_VLLM_HTTP", "http://127.0.0.1:8192"),
                "MAYA_PUBLIC_VOICE_VLLM_HTTP",
                {"http"},
                required_path="",
            ),
            vllm_ws_url=_require_loopback_url(
                os.getenv(
                    "MAYA_PUBLIC_VOICE_VLLM_WS",
                    "ws://127.0.0.1:8192/v1/audio/speech/stream",
                ),
                "MAYA_PUBLIC_VOICE_VLLM_WS",
                {"ws"},
                required_path="/v1/audio/speech/stream",
            ),
            gemma_runtime_mode=gemma_runtime_mode,
            gemma_http_url=_require_loopback_url(
                os.getenv(
                    "MAYA_PUBLIC_VOICE_GEMMA_HTTP",
                    (
                        "http://127.0.0.1:18193"
                        if gemma_runtime_mode == GEMMA_RUNTIME_EXTERNAL
                        else "http://127.0.0.1:8193"
                    ),
                ),
                "MAYA_PUBLIC_VOICE_GEMMA_HTTP",
                {"http"},
                required_path="",
            ),
            model_id=model_id,
            model_revision=model_revision,
            model_path=model_path,
            gemma_model_id=gemma_model_id,
            gemma_model_revision=gemma_model_revision,
            gemma_model_path=gemma_model_path,
            gemma_mmproj_path=gemma_mmproj_path,
            voice=voice,
            language=language,
            state_root=state_root,
            input_models_manifest=Path(
                os.getenv(
                    "MAYA_PUBLIC_VOICE_INPUT_MODELS_MANIFEST",
                    str(state_root / "input_models.json"),
                )
            ).expanduser(),
            max_turn_seconds=max_turn_seconds,
            allowed_origins=origin_values,
            started_at_epoch=int(os.getenv("MAYA_PUBLIC_VOICE_STARTED_AT_EPOCH", "0")),
            faster_whisper_http_url=faster_whisper_http_url,
            faster_whisper_timeout_seconds=faster_whisper_timeout_seconds,
            faster_whisper_enabled=faster_whisper_enabled,
            faster_whisper_embedded=faster_whisper_embedded,
            gemma_transcription_enabled=gemma_transcription_enabled,
            transcript_refinement_enabled=transcript_refinement_enabled,
        )
