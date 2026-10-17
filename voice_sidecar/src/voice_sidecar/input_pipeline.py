from __future__ import annotations

import asyncio
import importlib.metadata
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .config import (
    GEMMA_MODEL_REVISION,
    TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE,
    TRANSCRIPT_SUPERVISOR_MODEL_ID,
    TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
    TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
    TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
)
from .gemma import (
    GEMMA_AUDIO_PREVIEW_SECONDS,
    GEMMA_INPUT_MODES,
    GEMMA_MAX_PENDING_JOBS,
    GEMMA_PHASES,
    MAX_GEMMA_PROMPT_CHARS,
    MAX_GEMMA_STABLE_TEXT_CHARS,
    GemmaAudioTranscriber,
    GemmaCancelled,
    GemmaRequest,
    GemmaRuntimeError,
    GemmaScheduler,
    GemmaSessionConfig,
    completed_clauses,
    default_gemma_session_config,
    validate_gemma_context,
)
from .refinement import (
    FasterWhisperRefiner,
    PrimaryTranscript,
    PrimaryTranscriptionError,
    RefinementCancelled,
    RemoteFasterWhisperTranscriber,
)

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
MAX_INPUT_CHUNK_BYTES = SAMPLE_RATE * SAMPLE_WIDTH_BYTES
INPUT_PREROLL_MS = 1_000
INPUT_PREROLL_BYTES = SAMPLE_RATE * SAMPLE_WIDTH_BYTES * INPUT_PREROLL_MS // 1_000
COMPLETED_TURN_CACHE_LIMIT = 3
COMPLETED_TURN_CACHE_TTL_SECONDS = 10 * 60
MAX_REFINEMENT_INITIAL_PROMPT_CHARS = 1_000
MAX_REFINEMENT_HOTWORDS = 32
MAX_REFINEMENT_HOTWORD_CHARS = 64
MAX_REFINEMENT_HOTWORDS_TOTAL_CHARS = 512
BARGE_IN_CONFIRM_MS = 250
BARGE_IN_CONFIRM_BYTES = SAMPLE_RATE * SAMPLE_WIDTH_BYTES * BARGE_IN_CONFIRM_MS // 1_000
BARGE_IN_MIN_ENERGETIC_MS = 180
BARGE_IN_MIN_ENERGETIC_BYTES = (
    SAMPLE_RATE * SAMPLE_WIDTH_BYTES * BARGE_IN_MIN_ENERGETIC_MS // 1_000
)
# Keep Smart Turn completion provisional for a short amount of audio. Counting
# PCM instead of wall time lets already-queued resumed speech win the race before
# endpoint transcription blocks the FIFO worker.
ENDPOINT_RESUME_GRACE_MS = 300
ENDPOINT_RESUME_GRACE_BYTES = (
    SAMPLE_RATE * SAMPLE_WIDTH_BYTES * ENDPOINT_RESUME_GRACE_MS // 1_000
)
TRANSCRIPT_EVIDENCE_FRAME_MS = 20
MIN_TRANSCRIBABLE_ACTIVE_MS = 120
MIN_TRANSCRIBABLE_ENERGETIC_MS = 80
MIN_TRANSCRIBABLE_RMS = 0.01
MAX_TRANSCRIPT_WORDS_PER_ENERGETIC_SECOND = 8
TRANSCRIPT_WORD_SLACK = 1
_NO_SPEECH_REASONS = frozenset(
    {
        "insufficient_acoustic_evidence",
        "gemma_no_speech",
        "transcript_audio_mismatch",
    }
)


class InputSessionCapacityError(RuntimeError):
    """Raised when the loopback gateway already owns its one listen session."""


_TRANSCRIPT_SUPERVISOR_REQUIRED_FILES = {
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
}


@dataclass(frozen=True, slots=True)
class ComponentStatus:
    state: str
    detail: str
    required: bool = False

    def public(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class _CachedTurn:
    turn_id: str
    transcript: str
    pcm: bytearray
    created_monotonic: float
    expiry: asyncio.TimerHandle
    active_audio_offset: int = 0


@dataclass(slots=True)
class _RefinementJob:
    task: asyncio.Task[None]
    cancel: threading.Event


class _EnergyVad:
    """Conservative CPU fallback used only when Silero is unavailable."""

    def __init__(
        self,
        *,
        threshold: float = 0.018,
        start_ms: int = 80,
        stop_ms: int = 600,
    ) -> None:
        self._threshold = threshold
        self._start_samples = SAMPLE_RATE * start_ms // 1000
        self._stop_samples = SAMPLE_RATE * stop_ms // 1000
        self._speech_samples = 0
        self._silence_samples = 0
        self.triggered = False

    def feed(self, pcm: bytes) -> tuple[bool, bool, bool]:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        normalized: np.ndarray | None = None
        try:
            if samples.size == 0:
                return self.triggered, False, False
            normalized = samples / 32768.0
            rms = float(math.sqrt(float(np.mean(normalized * normalized))))
            voiced = rms >= self._threshold

            started = False
            ended = False
            if voiced:
                self._speech_samples += samples.size
                self._silence_samples = 0
                if not self.triggered and self._speech_samples >= self._start_samples:
                    self.triggered = True
                    started = True
            else:
                self._speech_samples = 0
                if self.triggered:
                    self._silence_samples += samples.size
                    if self._silence_samples >= self._stop_samples:
                        self.triggered = False
                        self._silence_samples = 0
                        ended = True
            return self.triggered, started, ended
        finally:
            samples.fill(0)
            if normalized is not None:
                normalized.fill(0)

    def reset(self) -> None:
        self._speech_samples = 0
        self._silence_samples = 0
        self.triggered = False


class _SileroVad:
    def __init__(
        self,
        model: Any,
        vad_iterator_type: Any,
        torch_module: Any,
        *,
        stop_ms: int,
    ) -> None:
        self._torch = torch_module
        self._iterator = vad_iterator_type(
            model,
            threshold=0.5,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=stop_ms,
            speech_pad_ms=120,
        )
        self._buffer = bytearray()
        self.triggered = False

    def feed(self, pcm: bytes) -> tuple[bool, bool, bool]:
        self._buffer.extend(pcm)
        started = False
        ended = False
        frame_bytes = 512 * SAMPLE_WIDTH_BYTES
        while len(self._buffer) >= frame_bytes:
            frame = bytearray(self._buffer[:frame_bytes])
            consumed = np.frombuffer(
                self._buffer,
                dtype=np.uint8,
                count=frame_bytes,
            )
            consumed.fill(0)
            del consumed
            del self._buffer[:frame_bytes]
            samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            try:
                tensor = self._torch.from_numpy(samples)
                event = self._iterator(tensor, return_seconds=False)
                if isinstance(event, dict):
                    if "start" in event:
                        self.triggered = True
                        started = True
                    if "end" in event:
                        self.triggered = False
                        ended = True
            finally:
                samples.fill(0)
                _wipe_bytearray(frame)
        return self.triggered, started, ended

    def reset(self) -> None:
        _wipe_bytearray(self._buffer)
        self._iterator.reset_states()
        self.triggered = False


class InputRuntime:
    """Loads reusable CPU model state and opens RAM-only input sessions."""

    def __init__(
        self,
        *,
        manifest_path: Path,
        max_turn_seconds: int,
        primary_transcriber: RemoteFasterWhisperTranscriber | None = None,
        primary_transcriber_enabled: bool | None = None,
        gemma_transcriber: GemmaAudioTranscriber | None = None,
        transcript_refinement_enabled: bool = False,
        gemma_scheduler: GemmaScheduler | None = None,
    ) -> None:
        self._manifest_path = manifest_path
        self._max_turn_seconds = max_turn_seconds
        self._primary_transcriber = primary_transcriber
        self._primary_transcriber_enabled = (
            primary_transcriber is not None
            if primary_transcriber_enabled is None
            else bool(primary_transcriber_enabled)
        )
        self._gemma_transcriber = gemma_transcriber
        self._transcript_refinement_enabled = transcript_refinement_enabled
        self._gemma_scheduler = gemma_scheduler
        self._silero_model: Any | None = None
        self._silero_loader: Any | None = None
        self._silero_iterator_type: Any | None = None
        self._torch: Any | None = None
        self._smart_turn_type: Any | None = None
        self._transcript_refiner: FasterWhisperRefiner | None = None
        self._active_session: InputSession | None = None
        self._statuses: dict[str, ComponentStatus] = {}
        self._load()

    @property
    def statuses(self) -> dict[str, dict[str, Any]]:
        return {name: status.public() for name, status in self._statuses.items()}

    def _load(self) -> None:
        manifest: dict[str, Any] = {}
        try:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            manifest = {}

        if self._transcript_refinement_enabled:
            self._load_transcript_supervisor(manifest)
        else:
            self._statuses["transcript_supervisor"] = ComponentStatus(
                "disabled",
                "Local CPU Faster Whisper transcript refinement is disabled",
            )

        try:
            import torch
            from silero_vad import VADIterator, load_silero_vad

            self._torch = torch
            self._silero_iterator_type = VADIterator
            self._silero_loader = load_silero_vad
            self._silero_model = load_silero_vad(onnx=True)
            self._statuses["silero_vad"] = ComponentStatus(
                "ready",
                "Silero ONNX VAD loaded",
            )
        except Exception as exc:
            self._statuses["silero_vad"] = ComponentStatus(
                "degraded",
                f"Silero is unavailable; conservative energy VAD is active ({type(exc).__name__})",
            )

        try:
            from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
                LocalSmartTurnAnalyzerV3,
            )

            self._smart_turn_type = LocalSmartTurnAnalyzerV3
            self._statuses["smart_turn"] = ComponentStatus(
                "ready",
                "Pipecat Local Smart Turn v3 is available",
            )
        except Exception as exc:
            self._statuses["smart_turn"] = ComponentStatus(
                "degraded",
                f"Smart Turn is unavailable; VAD silence closes the turn ({type(exc).__name__})",
            )

    def _load_transcript_supervisor(self, manifest: dict[str, Any]) -> None:
        try:
            if int(manifest.get("schema_version") or 0) < 2:
                raise ValueError("input model manifest requires reprovisioning")
            supervisor = manifest.get("transcript_supervisor")
            if not isinstance(supervisor, dict) or supervisor.get("status") != "ready":
                raise ValueError("transcript supervisor snapshot is unavailable")
            expected = {
                "package_version": TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION,
                "runtime_package_version": TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION,
                "model_id": TRANSCRIPT_SUPERVISOR_MODEL_ID,
                "revision": TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
                "device": "cpu",
                "compute_type": TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE,
            }
            for field, value in expected.items():
                if supervisor.get(field) != value:
                    raise ValueError(
                        f"transcript supervisor {field} does not match its pin"
                    )
            if (
                importlib.metadata.version("faster-whisper")
                != TRANSCRIPT_SUPERVISOR_PACKAGE_VERSION
            ):
                raise ValueError("faster-whisper package pin does not match")
            if (
                importlib.metadata.version("ctranslate2")
                != TRANSCRIPT_SUPERVISOR_RUNTIME_VERSION
            ):
                raise ValueError("ctranslate2 package pin does not match")
            model_path = Path(str(supervisor.get("model_path") or "")).expanduser()
            expected_model_path = (
                self._manifest_path.parent
                / "models"
                / "faster-whisper-large-v3-turbo"
                / TRANSCRIPT_SUPERVISOR_MODEL_REVISION
            ).resolve()
            if model_path.resolve() != expected_model_path:
                raise ValueError(
                    "transcript supervisor path is outside its pinned model directory"
                )
            if not expected_model_path.is_dir():
                raise FileNotFoundError(expected_model_path)
            expected_digest_manifest = (
                self._manifest_path.parent
                / "provenance"
                / "faster-whisper-large-v3-turbo-files.sha256"
            ).resolve()
            digest_manifest = Path(
                str(supervisor.get("digest_manifest") or "")
            ).expanduser()
            if (
                digest_manifest.resolve() != expected_digest_manifest
                or not expected_digest_manifest.is_file()
            ):
                raise ValueError(
                    "transcript supervisor digest provenance is unavailable"
                )
            missing = sorted(
                name
                for name in _TRANSCRIPT_SUPERVISOR_REQUIRED_FILES
                if not (expected_model_path / name).is_file()
            )
            if missing:
                raise FileNotFoundError(expected_model_path / missing[0])
            self._transcript_refiner = FasterWhisperRefiner(
                model_path=expected_model_path,
                model_id=TRANSCRIPT_SUPERVISOR_MODEL_ID,
                model_revision=TRANSCRIPT_SUPERVISOR_MODEL_REVISION,
                compute_type=TRANSCRIPT_SUPERVISOR_COMPUTE_TYPE,
            )
            self._statuses["transcript_supervisor"] = ComponentStatus(
                "ready",
                "Faster Whisper large-v3-turbo CPU int8 snapshot is ready",
            )
        except Exception as exc:
            self._transcript_refiner = None
            self._statuses["transcript_supervisor"] = ComponentStatus(
                "degraded",
                f"Post-turn transcript refinement is unavailable ({type(exc).__name__}: {exc})",
            )

    def open_session(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        preset: str = "balanced",
        gemma_config: GemmaSessionConfig | None = None,
    ) -> InputSession:
        if self._active_session is not None:
            raise InputSessionCapacityError(
                "The local voice gateway already has an active listen session."
            )
        session_statuses = self.statuses
        stop_ms = {
            "responsive": 350,
            "balanced": 600,
            "patient": 900,
        }.get(preset, 600)
        if (
            self._silero_model is not None
            and self._silero_loader is not None
            and self._silero_iterator_type is not None
            and self._torch is not None
        ):
            try:
                session_silero_model = self._silero_loader(onnx=True)
                vad: Any = _SileroVad(
                    session_silero_model,
                    self._silero_iterator_type,
                    self._torch,
                    stop_ms=stop_ms,
                )
            except Exception as exc:
                vad = _EnergyVad(stop_ms=stop_ms)
                session_statuses["silero_vad"] = ComponentStatus(
                    "degraded",
                    "Silero session initialization failed; conservative energy "
                    f"VAD is active ({type(exc).__name__})",
                ).public()
        else:
            vad = _EnergyVad(stop_ms=stop_ms)

        smart_turn = None
        if self._smart_turn_type is not None:
            try:
                smart_turn = self._smart_turn_type(
                    sample_rate=SAMPLE_RATE,
                    cpu_count=1,
                )
                # Pipecat retains the constructor value as its fixed-rate
                # preference but does not populate the effective sample rate
                # until the pipeline calls set_sample_rate().
                smart_turn.set_sample_rate(SAMPLE_RATE)
            except Exception as exc:
                smart_turn = None
                session_statuses["smart_turn"] = ComponentStatus(
                    "degraded",
                    f"Smart Turn session initialization failed ({type(exc).__name__})",
                ).public()

        session = InputSession(
            loop=loop,
            vad=vad,
            smart_turn=smart_turn,
            statuses=session_statuses,
            max_turn_seconds=self._max_turn_seconds,
            transcript_refiner=self._transcript_refiner,
            primary_transcriber=self._primary_transcriber,
            primary_transcriber_enabled=self._primary_transcriber_enabled,
            gemma_transcriber=self._gemma_transcriber,
            gemma_scheduler=self._gemma_scheduler,
            gemma_config=gemma_config,
            on_close=self._release_session,
        )
        self._active_session = session
        return session

    def _release_session(self, session: InputSession) -> None:
        if self._active_session is session:
            self._active_session = None


class InputSession:
    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        vad: Any,
        smart_turn: Any | None,
        statuses: dict[str, dict[str, Any]],
        max_turn_seconds: int,
        transcript_refiner: FasterWhisperRefiner | None,
        primary_transcriber: RemoteFasterWhisperTranscriber | None = None,
        primary_transcriber_enabled: bool | None = None,
        gemma_transcriber: GemmaAudioTranscriber | None = None,
        gemma_scheduler: GemmaScheduler | None = None,
        gemma_config: GemmaSessionConfig | None = None,
        on_close: Callable[[InputSession], None] | None = None,
    ) -> None:
        self._loop = loop
        self._vad = vad
        self._smart_turn = smart_turn
        self._transcript_refiner = transcript_refiner
        self._primary_transcriber = primary_transcriber
        self._primary_transcriber_enabled = (
            primary_transcriber is not None
            if primary_transcriber_enabled is None
            else bool(primary_transcriber_enabled)
        )
        self._gemma_transcriber = gemma_transcriber
        self._gemma_scheduler = gemma_scheduler
        self._gemma_config = gemma_config or default_gemma_session_config()
        self._on_close = on_close
        self._statuses = statuses
        self._max_turn_bytes = max_turn_seconds * SAMPLE_RATE * SAMPLE_WIDTH_BYTES
        self._events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._turn_audio = bytearray()
        self._inflight_completed_audio: bytearray | None = None
        self._pre_roll = bytearray()
        self._speech_active = False
        self._closed = False
        self._active_turn_id: str | None = None
        self._cached_turns: OrderedDict[str, _CachedTurn] = OrderedDict()
        self._refinement_jobs: dict[str, _RefinementJob] = {}
        self._gemma_jobs: dict[str, asyncio.Task[None]] = {}
        self._gemma_cancel_reasons: dict[str, str] = {}
        self._gemma_audio_updated = asyncio.Event()
        self._active_audio_offset = 0
        self._transcript_initial_prompt: str | None = None
        self._transcript_hotwords: tuple[str, ...] = ()
        self._active_primary_request_id: str | None = None
        self._active_primary_task: asyncio.Task[Any] | None = None
        self._active_primary_provider: str | None = None
        self._primary_cancel_requested: set[str] = set()
        self._barge_in_eligible = isinstance(vad, _SileroVad)
        self._barge_in_emitted = False
        self._barge_in_observed_bytes = 0
        self._barge_in_energetic_bytes = 0
        self._barge_in_rms_threshold = 0.018
        self._endpoint_resume_pending = False
        self._endpoint_resume_silence_bytes = 0

    @property
    def events(self) -> asyncio.Queue[dict[str, Any]]:
        return self._events

    def start(self) -> None:
        self._emit(
            {
                "type": "session.capabilities",
                "detector": (
                    "silero_vad" if self._barge_in_eligible else "energy_fallback"
                ),
                "bargeInEligible": self._barge_in_eligible,
            }
        )
        for name, status in self._statuses.items():
            if status["state"] not in {"ready", "disabled"}:
                self._emit(
                    {
                        "type": "error",
                        "code": f"input.{name}_unavailable",
                        "message": status["detail"],
                        "recoverable": True,
                    }
                )

    async def feed(self, pcm: bytes) -> None:
        if self._closed:
            return
        if not pcm:
            return
        if len(pcm) % SAMPLE_WIDTH_BYTES:
            raise ValueError("PCM16LE input must contain complete 16-bit samples")
        if len(pcm) > MAX_INPUT_CHUNK_BYTES:
            raise ValueError("one audio frame may contain at most one second of audio")

        if not self._speech_active:
            self._append_pre_roll(pcm)

        is_speech, started, ended = self._vad.feed(pcm)
        opened_turn = False
        if started and not self._speech_active:
            self._speech_active = True
            self._turn_audio = self._pre_roll
            self._pre_roll = bytearray()
            self._active_audio_offset = _speech_onset_offset(
                self._turn_audio,
                fallback=max(0, len(self._turn_audio) - len(pcm)),
            )
            opened_turn = True
            turn_id = self._begin_turn()
            self._begin_barge_in_confirmation(pcm)
            self._emit(
                {
                    "type": "speech.start",
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "detector": (
                        "silero_vad" if self._barge_in_eligible else "energy_fallback"
                    ),
                    "bargeInEligible": self._barge_in_eligible,
                }
            )

        if self._speech_active and not opened_turn:
            self._turn_audio.extend(pcm)
        if self._speech_active:
            self._gemma_audio_updated.set()
            if not opened_turn:
                self._observe_barge_in_confirmation(pcm)

        resumed_during_endpoint_grace = bool(
            self._endpoint_resume_pending and (is_speech or started)
        )
        if resumed_during_endpoint_grace:
            self._clear_endpoint_resume_grace()

        analyzer_state = None
        if self._smart_turn is not None:
            try:
                analyzer_state = self._smart_turn.append_audio(pcm, is_speech)
            except Exception as exc:
                self._smart_turn = None
                self._emit(
                    {
                        "type": "error",
                        "code": "input.smart_turn_failed",
                        "message": f"Smart Turn was disabled: {type(exc).__name__}",
                        "recoverable": True,
                    }
                )

        if self._speech_active and self._endpoint_resume_pending:
            self._endpoint_resume_silence_bytes += len(pcm)
            if self._endpoint_resume_silence_bytes >= ENDPOINT_RESUME_GRACE_BYTES:
                await self._finish_turn()
                return

        if (
            self._speech_active
            and not self._endpoint_resume_pending
            and not (is_speech or started)
            and self._is_complete_state(analyzer_state)
        ):
            self._begin_endpoint_resume_grace()

        if ended and self._speech_active and not self._endpoint_resume_pending:
            if self._smart_turn is None:
                await self._finish_turn()
                return
            try:
                state, _metrics = await self._smart_turn.analyze_end_of_turn()
            except Exception as exc:
                self._smart_turn = None
                self._emit(
                    {
                        "type": "error",
                        "code": "input.smart_turn_analysis_failed",
                        "message": f"Smart Turn analysis failed: {type(exc).__name__}",
                        "recoverable": True,
                    }
                )
                await self._finish_turn()
                return
            if self._is_complete_state(state):
                self._begin_endpoint_resume_grace()

        if self._speech_active and len(self._turn_audio) >= self._max_turn_bytes:
            self._emit(
                {
                    "type": "error",
                    "code": "input.turn_limit",
                    "message": "The configured in-memory turn limit was reached.",
                    "recoverable": True,
                    "turnId": self._active_turn_id,
                    "captureId": self._active_turn_id,
                }
            )
            await self._finish_turn()

    async def handle_control(self, payload: Any) -> None:
        """Handle the closed transcript-refinement and Gemma control surface."""

        if not isinstance(payload, dict):
            raise ValueError("listen control message must be a JSON object")
        message_type = payload.get("type")
        if message_type == "transcript.context":
            self._update_transcript_context(payload)
            return
        if message_type == "transcript.primary.cancel":
            await self._cancel_primary_control(payload)
            return
        if message_type == "gemma.context":
            self._update_gemma_context(payload)
            return
        if message_type == "gemma.config":
            self._update_gemma_config(payload)
            return
        if message_type == "gemma.request":
            self._request_gemma(payload)
            return
        if message_type == "gemma.cancel":
            self._cancel_gemma_control(payload)
            return
        if message_type not in {
            "transcript.refine.request",
            "transcript.refine.cancel",
        }:
            raise ValueError(
                "listen text messages must be transcript.context, "
                "transcript.primary.cancel, transcript.refine.*, "
                "gemma.context, gemma.config, "
                "gemma.request, or gemma.cancel"
            )
        if message_type == "transcript.refine.request":
            allowed_fields = {"type", "turnId", "initialPrompt", "hotwords"}
        else:
            allowed_fields = {"type", "turnId"}
        if not {"type", "turnId"} <= set(payload) or not set(payload) <= allowed_fields:
            if message_type == "transcript.refine.request":
                raise ValueError(
                    "transcript.refine.request accepts type, turnId, initialPrompt, and hotwords"
                )
            raise ValueError("transcript.refine.cancel accepts only type and turnId")
        turn_id = payload.get("turnId")
        if (
            not isinstance(turn_id, str)
            or not turn_id
            or len(turn_id) > 128
            or not turn_id.isprintable()
        ):
            raise ValueError(
                "turnId must be a non-empty string of at most 128 characters"
            )

        if message_type == "transcript.refine.request":
            initial_prompt = _validated_initial_prompt(payload.get("initialPrompt"))
            hotwords = _validated_hotwords(payload.get("hotwords"))
            await self._request_refinement(
                turn_id,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
            )
        else:
            self._cancel_refinement(turn_id)

    async def _cancel_primary_control(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"type", "turnId"}:
            raise ValueError("transcript.primary.cancel requires only type and turnId")
        turn_id = payload.get("turnId")
        if (
            not isinstance(turn_id, str)
            or not turn_id
            or len(turn_id) > 128
            or not turn_id.isprintable()
        ):
            raise ValueError(
                "turnId must be a non-empty string of at most 128 characters"
            )
        self._primary_cancel_requested.add(turn_id)
        if turn_id == self._active_primary_request_id:
            task = self._active_primary_task
            if task is not None and not task.done():
                task.cancel()
            if (
                self._active_primary_provider == "gemma_e4"
                and self._gemma_transcriber is not None
            ):
                with suppress(Exception):
                    self._gemma_transcriber.cancel(turn_id)
            elif (
                self._active_primary_provider == "faster_whisper_gpu"
                and self._primary_transcriber is not None
            ):
                with suppress(Exception):
                    await asyncio.wait_for(
                        self._primary_transcriber.cancel(turn_id),
                        timeout=0.1,
                    )

    def _update_transcript_context(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"type", "initialPrompt", "hotwords"}:
            raise ValueError(
                "transcript.context requires only type, initialPrompt, and hotwords"
            )
        self._transcript_initial_prompt = _validated_initial_prompt(
            payload.get("initialPrompt")
        )
        self._transcript_hotwords = _validated_hotwords(payload.get("hotwords"))

    def _update_gemma_context(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"type", "revision", "messages"}:
            raise ValueError("gemma.context requires only type, revision, and messages")
        context = validate_gemma_context(
            {
                "revision": payload.get("revision"),
                "messages": payload.get("messages"),
            }
        )
        current = self._gemma_config
        self._gemma_config = GemmaSessionConfig(
            enabled=current.enabled,
            input_mode=current.input_mode,
            context=context,
            model=current.model,
        )

    def _update_gemma_config(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"type", "enabled", "input_mode"}:
            raise ValueError("gemma.config requires only type, enabled, and input_mode")
        enabled = payload.get("enabled")
        input_mode = payload.get("input_mode")
        if not isinstance(enabled, bool):
            raise ValueError("gemma.config enabled must be a boolean")
        if input_mode not in GEMMA_INPUT_MODES:
            raise ValueError(
                "gemma.config input_mode must be stable_text, audio_preview, or endpoint_audio"
            )
        previous = self._gemma_config
        self._gemma_config = GemmaSessionConfig(
            enabled=enabled,
            input_mode=input_mode,
            context=previous.context,
            model=previous.model,
        )
        if not enabled or input_mode != previous.input_mode:
            for operation_id in tuple(self._gemma_jobs):
                self._cancel_gemma(operation_id, "gemma_configuration_changed")

    def _request_gemma(self, payload: dict[str, Any]) -> None:
        allowed = {
            "type",
            "operation_id",
            "capture_id",
            "input_mode",
            "phase",
            "stable_text",
            "prompt",
            "priority",
        }
        required = {
            "type",
            "operation_id",
            "capture_id",
            "input_mode",
            "phase",
        }
        if not required <= set(payload) or not set(payload) <= allowed:
            raise ValueError(
                "gemma.request requires type, operation_id, capture_id, input_mode, "
                "and phase; stable_text, prompt, and priority are optional"
            )
        operation_id = _validated_control_id(
            payload.get("operation_id"),
            "operation_id",
        )
        capture_id = _validated_control_id(payload.get("capture_id"), "capture_id")
        input_mode = payload.get("input_mode")
        phase = payload.get("phase")
        if input_mode not in GEMMA_INPUT_MODES:
            raise ValueError(
                "gemma.request input_mode must be stable_text, audio_preview, or endpoint_audio"
            )
        if phase not in GEMMA_PHASES:
            raise ValueError(
                "gemma.request phase must be initial, perception, or delivery_rescue"
            )
        stable_text = _validated_optional_text(
            payload.get("stable_text"),
            "stable_text",
            MAX_GEMMA_STABLE_TEXT_CHARS,
        )
        prompt = _validated_optional_text(
            payload.get("prompt"),
            "prompt",
            MAX_GEMMA_PROMPT_CHARS,
        )
        if input_mode == "stable_text" and stable_text is None:
            raise ValueError("stable_text mode requires gemma.request stable_text")
        if input_mode != "stable_text" and stable_text is not None:
            raise ValueError("stable_text is accepted only for stable_text mode")
        priority_value = payload.get("priority")
        if priority_value is None:
            priority = {
                "delivery_rescue": 0,
                "perception": 5,
                "initial": 10,
            }[phase]
        elif (
            isinstance(priority_value, bool)
            or not isinstance(priority_value, int)
            or not 0 <= priority_value <= 100
        ):
            raise ValueError("gemma.request priority must be an integer from 0 to 100")
        else:
            priority = priority_value
        if operation_id in self._gemma_jobs:
            raise ValueError("gemma.request operation_id must be unique in the session")
        if len(self._gemma_jobs) >= GEMMA_MAX_PENDING_JOBS:
            self._emit_gemma_error(
                operation_id=operation_id,
                capture_id=capture_id,
                input_mode=input_mode,
                phase=phase,
                code="gemma_scheduler_capacity_exceeded",
                message="Gemma session pending-job capacity is exhausted.",
                elapsed_ms=0,
            )
            return

        request = GemmaRequest(
            operation_id=operation_id,
            capture_id=capture_id,
            input_mode=input_mode,
            phase=phase,
            stable_text=stable_text,
            prompt=prompt,
            priority=priority,
        )
        task = asyncio.create_task(self._run_gemma_request(request))
        self._gemma_jobs[operation_id] = task

    def _cancel_gemma_control(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"type", "operation_id", "reason"}:
            raise ValueError(
                "gemma.cancel requires only type, operation_id, and reason"
            )
        operation_id = _validated_control_id(
            payload.get("operation_id"),
            "operation_id",
        )
        reason = _validated_control_id(payload.get("reason"), "reason")
        if not self._cancel_gemma(operation_id, reason):
            self._emit_gemma_error(
                operation_id=operation_id,
                capture_id=None,
                input_mode=None,
                phase=None,
                code="gemma_operation_not_running",
                message="No Gemma request is running with this operation ID.",
                elapsed_ms=0,
            )

    def _cancel_gemma(self, operation_id: str, reason: str) -> bool:
        if operation_id not in self._gemma_jobs:
            return False
        self._gemma_cancel_reasons[operation_id] = reason
        if self._gemma_scheduler is not None:
            self._gemma_scheduler.cancel(operation_id, reason)
        self._gemma_audio_updated.set()
        return True

    async def _run_gemma_request(self, request: GemmaRequest) -> None:
        started = time.monotonic()
        clause_buffer = ""
        clause_sequence = 0

        def elapsed_ms() -> int:
            return max(0, round((time.monotonic() - started) * 1_000))

        def common() -> dict[str, Any]:
            return {
                "operationId": request.operation_id,
                "captureId": request.capture_id,
                "inputMode": request.input_mode,
                "phase": request.phase,
                "elapsedMs": elapsed_ms(),
            }

        def on_start(queued_ms: int) -> None:
            self._emit(
                {
                    "type": "gemma.started",
                    **common(),
                    "queuedMs": queued_ms,
                    "model": {
                        "id": self._gemma_config.model,
                        "revision": GEMMA_MODEL_REVISION,
                        "quantization": "Q4_0",
                    },
                }
            )

        def on_delta(delta: str) -> None:
            nonlocal clause_buffer, clause_sequence
            self._emit({"type": "gemma.text.delta", **common(), "delta": delta})
            clause_buffer += delta
            clauses, clause_buffer = completed_clauses(clause_buffer)
            for clause in clauses:
                clause_sequence += 1
                self._emit(
                    {
                        "type": "gemma.clause.ready",
                        **common(),
                        "sequence": clause_sequence,
                        "text": clause,
                    }
                )

        try:
            pending_cancel = self._gemma_cancel_reasons.get(request.operation_id)
            if pending_cancel is not None:
                raise GemmaCancelled(pending_cancel)
            if not self._gemma_config.enabled:
                raise GemmaRuntimeError(
                    "gemma_disabled",
                    "Gemma is disabled for this listen session.",
                )
            if request.input_mode != self._gemma_config.input_mode:
                raise GemmaRuntimeError(
                    "gemma_input_mode_mismatch",
                    "Gemma request input_mode does not match the session configuration.",
                )
            scheduler = self._gemma_scheduler
            if scheduler is None:
                raise GemmaRuntimeError(
                    "gemma_runtime_unavailable",
                    "The local Gemma scheduler is unavailable.",
                )
            pcm = await self._resolve_gemma_audio(request)
            pending_cancel = self._gemma_cancel_reasons.get(request.operation_id)
            if pending_cancel is not None:
                _wipe_bytearray(pcm)
                raise GemmaCancelled(pending_cancel)
            text = await scheduler.submit(
                request,
                context=self._gemma_config.context,
                pcm=pcm,
                on_start=on_start,
                on_delta=on_delta,
            )
            pending_cancel = self._gemma_cancel_reasons.get(request.operation_id)
            if pending_cancel is not None:
                raise GemmaCancelled(pending_cancel)
            self._emit(
                {
                    "type": "gemma.completed",
                    **common(),
                    "text": text,
                    "clauseCount": clause_sequence,
                    "model": {
                        "id": self._gemma_config.model,
                        "revision": GEMMA_MODEL_REVISION,
                        "quantization": "Q4_0",
                    },
                }
            )
        except GemmaCancelled as exc:
            self._emit(
                {
                    "type": "gemma.cancelled",
                    **common(),
                    "reason": exc.reason,
                }
            )
        except asyncio.CancelledError:
            self._emit(
                {
                    "type": "gemma.cancelled",
                    **common(),
                    "reason": self._gemma_cancel_reasons.get(
                        request.operation_id,
                        "cancelled",
                    ),
                }
            )
        except GemmaRuntimeError as exc:
            self._emit_gemma_error(
                operation_id=request.operation_id,
                capture_id=request.capture_id,
                input_mode=request.input_mode,
                phase=request.phase,
                code=exc.code,
                message=str(exc),
                elapsed_ms=elapsed_ms(),
            )
        except Exception as exc:
            self._emit_gemma_error(
                operation_id=request.operation_id,
                capture_id=request.capture_id,
                input_mode=request.input_mode,
                phase=request.phase,
                code="gemma_request_failed",
                message=f"Local Gemma request failed: {type(exc).__name__}.",
                elapsed_ms=elapsed_ms(),
            )
        finally:
            current = self._gemma_jobs.get(request.operation_id)
            if current is asyncio.current_task():
                self._gemma_jobs.pop(request.operation_id, None)
            self._gemma_cancel_reasons.pop(request.operation_id, None)

    async def _resolve_gemma_audio(self, request: GemmaRequest) -> bytearray | None:
        if request.input_mode == "stable_text":
            if (
                request.capture_id != self._active_turn_id
                and request.capture_id not in self._cached_turns
            ):
                raise GemmaRuntimeError(
                    "gemma_capture_not_available",
                    "The requested capture is not active or cached.",
                )
            return None
        if request.input_mode == "endpoint_audio":
            cached = self._cached_turns.get(request.capture_id)
            if cached is not None:
                return bytearray(cached.pcm)
            if (
                request.capture_id == self._active_turn_id
                and self._inflight_completed_audio is not None
            ):
                return bytearray(self._inflight_completed_audio)
            raise GemmaRuntimeError(
                "gemma_endpoint_audio_not_ready",
                "Completed endpoint audio is not present in RAM.",
            )

        preview_bytes = GEMMA_AUDIO_PREVIEW_SECONDS * SAMPLE_RATE * SAMPLE_WIDTH_BYTES
        while True:
            if self._closed:
                raise GemmaCancelled("session_closed")
            pending_cancel = self._gemma_cancel_reasons.get(request.operation_id)
            if pending_cancel is not None:
                raise GemmaCancelled(pending_cancel)
            if request.capture_id == self._active_turn_id:
                active_pcm = (
                    self._turn_audio
                    if self._turn_audio
                    else self._inflight_completed_audio
                )
                available = max(
                    0,
                    (
                        len(active_pcm) - self._active_audio_offset
                        if active_pcm is not None
                        else 0
                    ),
                )
                if available >= preview_bytes:
                    start = self._active_audio_offset
                    return bytearray(active_pcm[start : start + preview_bytes])
                if self._inflight_completed_audio is not None:
                    start = self._active_audio_offset
                    end = min(
                        len(self._inflight_completed_audio),
                        start + preview_bytes,
                    )
                    if end > start:
                        return bytearray(self._inflight_completed_audio[start:end])
                    raise GemmaRuntimeError(
                        "gemma_audio_preview_empty",
                        "The completed capture contains no active preview audio.",
                    )
            else:
                cached = self._cached_turns.get(request.capture_id)
                if cached is not None:
                    start = cached.active_audio_offset
                    end = min(len(cached.pcm), start + preview_bytes)
                    if end > start:
                        return bytearray(cached.pcm[start:end])
                    raise GemmaRuntimeError(
                        "gemma_audio_preview_empty",
                        "The completed capture contains no active preview audio.",
                    )
                raise GemmaRuntimeError(
                    "gemma_capture_not_available",
                    "The requested preview capture is not active or cached.",
                )
            self._gemma_audio_updated.clear()
            if (
                request.capture_id == self._active_turn_id
                and len(self._turn_audio) - self._active_audio_offset >= preview_bytes
            ):
                continue
            await self._gemma_audio_updated.wait()

    def _emit_gemma_error(
        self,
        *,
        operation_id: str,
        capture_id: str | None,
        input_mode: str | None,
        phase: str | None,
        code: str,
        message: str,
        elapsed_ms: int,
    ) -> None:
        event: dict[str, Any] = {
            "type": "gemma.error",
            "operationId": operation_id,
            "code": code,
            "message": message,
            "recoverable": True,
            "elapsedMs": elapsed_ms,
        }
        if capture_id is not None:
            event["captureId"] = capture_id
        if input_mode is not None:
            event["inputMode"] = input_mode
        if phase is not None:
            event["phase"] = phase
        self._emit(event)

    def report_control_error(self, message: str) -> None:
        self._emit(
            {
                "type": "error",
                "code": "listen.invalid_control",
                "message": message,
                "recoverable": True,
            }
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with suppress(Exception):
                self._vad.reset()
            if self._smart_turn is not None:
                with suppress(Exception):
                    await self._smart_turn.cleanup()
            for job in self._refinement_jobs.values():
                job.cancel.set()
            active_primary_request_id = self._active_primary_request_id
            active_primary_task = self._active_primary_task
            if active_primary_request_id is not None:
                self._primary_cancel_requested.add(active_primary_request_id)
            if active_primary_task is not None and not active_primary_task.done():
                active_primary_task.cancel()
            if active_primary_request_id is not None:
                if (
                    self._active_primary_provider == "gemma_e4"
                    and self._gemma_transcriber is not None
                ):
                    with suppress(Exception):
                        self._gemma_transcriber.cancel(active_primary_request_id)
                elif (
                    self._active_primary_provider == "faster_whisper_gpu"
                    and self._primary_transcriber is not None
                ):
                    with suppress(Exception):
                        await self._primary_transcriber.cancel(
                            active_primary_request_id
                        )
            gemma_tasks = tuple(self._gemma_jobs.items())
            for operation_id, task in gemma_tasks:
                self._gemma_cancel_reasons[operation_id] = "session_closed"
                if self._gemma_scheduler is not None:
                    self._gemma_scheduler.cancel(
                        operation_id,
                        "session_closed",
                    )
                # End the session-owned request task as well as the
                # scheduler-owned inference. GemmaScheduler.submit() performs
                # a bounded cleanup wait before yielding cancellation, so a
                # transport that suppresses cancellation cannot keep the
                # listen session open indefinitely.
                task.cancel()
            self._gemma_audio_updated.set()
            if gemma_tasks:
                await asyncio.gather(
                    *(task for _operation_id, task in gemma_tasks),
                    return_exceptions=True,
                )
            self._gemma_config = default_gemma_session_config()
            self._wipe_cached_turns()
            self._discard_turn()
        finally:
            on_close = self._on_close
            self._on_close = None
            if on_close is not None:
                on_close(self)

    async def _finish_turn(self) -> None:
        if not self._speech_active:
            return
        try:
            await self._finish_turn_impl()
        finally:
            completed_audio = self._inflight_completed_audio
            if completed_audio is not None and not any(
                cached.pcm is completed_audio for cached in self._cached_turns.values()
            ):
                _wipe_bytearray(completed_audio)
            self._inflight_completed_audio = None
            self._discard_turn()
            with suppress(Exception):
                self._vad.reset()
            if self._smart_turn is not None:
                try:
                    self._smart_turn.clear()
                except Exception:
                    self._smart_turn = None

    async def _finish_turn_impl(self) -> None:
        if not self._speech_active:
            return
        endpoint_started = time.perf_counter()
        self._speech_active = False
        turn_id = self._active_turn_id
        if turn_id is None:
            turn_id = self._begin_turn()
        acoustic_observations = _bounded_acoustic_observations(self._turn_audio)
        speech_evidence = _transcribable_speech_evidence(
            self._turn_audio,
            active_audio_offset=self._active_audio_offset,
        )

        self._emit(
            {
                "type": "speech.end",
                "turnId": turn_id,
                "captureId": turn_id,
            }
        )
        completed_audio = self._turn_audio
        self._inflight_completed_audio = completed_audio
        self._turn_audio = bytearray()
        self._gemma_audio_updated.set()
        # Give an already-requested short preview one scheduling turn to take
        # its bounded copy before endpoint cleanup wipes this RAM-only capture.
        await asyncio.sleep(0)

        final_text = ""
        source: str | None = None
        model: dict[str, Any] | None = None
        language: str | None = None
        language_probability: float | None = None
        vocal_context: dict[str, Any] | None = None
        timing: dict[str, int] = {}
        primary: PrimaryTranscript | None = None
        transcription_attempts = 0
        primary_error: str | None = (
            None if speech_evidence["eligible"] else "insufficient_acoustic_evidence"
        )
        gemma_transcriber = self._gemma_transcriber
        if gemma_transcriber is not None and primary_error is None:
            self._emit(
                {
                    "type": "transcript.primary.started",
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "source": "gemma_e4",
                    "model": {
                        "id": gemma_transcriber.model_id,
                        "revision": gemma_transcriber.model_revision,
                        "device": gemma_transcriber.device,
                        "computeType": gemma_transcriber.compute_type,
                    },
                    "contextHints": {
                        "hotwordCount": len(self._transcript_hotwords),
                    },
                }
            )
            self._active_primary_request_id = turn_id
            self._active_primary_provider = "gemma_e4"
            try:
                if turn_id in self._primary_cancel_requested:
                    primary_error = "gemma_transcript_cancelled"
                else:
                    gemma_task = asyncio.create_task(
                        gemma_transcriber.transcribe(
                            completed_audio,
                            request_id=turn_id,
                            hotwords=self._transcript_hotwords,
                        )
                    )
                    self._active_primary_task = gemma_task
                    try:
                        gemma_result = await asyncio.wait_for(
                            gemma_task,
                            timeout=gemma_transcriber.timeout_seconds,
                        )
                    except TimeoutError:
                        gemma_transcriber.cancel(turn_id, "transcription_timeout")
                        primary_error = "gemma_transcript_timeout"
                    except asyncio.CancelledError:
                        if turn_id not in self._primary_cancel_requested:
                            raise
                        primary_error = "gemma_transcript_cancelled"
                    except GemmaCancelled:
                        primary_error = "gemma_transcript_cancelled"
                    except GemmaRuntimeError as exc:
                        primary_error = exc.code
                    except Exception:
                        primary_error = "gemma_transcript_failed"
                    else:
                        final_text = gemma_result.text
                        transcription_attempts = gemma_result.attempt_count
                        source = "gemma_e4"
                        model = {
                            "id": gemma_result.model_id,
                            "revision": gemma_result.model_revision,
                            "device": gemma_transcriber.device,
                            "computeType": gemma_transcriber.compute_type,
                            "promptVersion": gemma_result.prompt_version,
                        }
                        timing = {
                            "remoteQueueMs": gemma_result.queue_ms,
                            "remoteInferenceMs": gemma_result.inference_ms,
                            "remoteTotalMs": gemma_result.total_ms,
                        }
                        vocal_context = gemma_result.vocal_context.public()
                        if not final_text:
                            primary_error = "gemma_no_speech"
                        elif not _transcript_matches_audio_evidence(
                            final_text,
                            speech_evidence,
                        ):
                            final_text = ""
                            primary_error = "transcript_audio_mismatch"
                    if turn_id in self._primary_cancel_requested:
                        final_text = ""
                        source = None
                        model = None
                        vocal_context = None
                        primary_error = "gemma_transcript_cancelled"
            finally:
                if self._active_primary_request_id == turn_id:
                    self._active_primary_request_id = None
                    self._active_primary_task = None
                    self._active_primary_provider = None

        # Faster Whisper is the normal canonical endpoint recognizer. The
        # preceding Gemma-transcription branch exists only for the explicit
        # compatibility flag; when that branch is disabled, Whisper runs here
        # directly after the acoustic-evidence check.
        primary_transcriber = self._primary_transcriber
        if (
            not final_text
            and primary_error
            not in (
                _NO_SPEECH_REASONS
                | {
                    "gemma_transcript_cancelled",
                }
            )
            and self._primary_transcriber_enabled
            and primary_transcriber is not None
        ):
            self._emit(
                {
                    "type": "transcript.primary.started",
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "source": "faster_whisper_gpu",
                    "fallbackFrom": "gemma_e4"
                    if gemma_transcriber is not None
                    else None,
                    "model": {
                        "id": primary_transcriber.model_id,
                        "revision": primary_transcriber.model_revision,
                        "device": primary_transcriber.device,
                        "computeType": primary_transcriber.compute_type,
                    },
                    "contextHints": {
                        "initialPrompt": self._transcript_initial_prompt is not None,
                        "hotwordCount": len(self._transcript_hotwords),
                    },
                }
            )
            self._active_primary_request_id = turn_id
            self._active_primary_provider = "faster_whisper_gpu"
            try:
                primary_task = asyncio.create_task(
                    primary_transcriber.transcribe(
                        completed_audio,
                        request_id=turn_id,
                        initial_prompt=self._transcript_initial_prompt,
                        hotwords=self._transcript_hotwords,
                    )
                )
                self._active_primary_task = primary_task
                try:
                    primary = await asyncio.wait_for(
                        primary_task,
                        timeout=primary_transcriber.timeout_seconds,
                    )
                except TimeoutError:
                    primary_error = "primary_timeout"
                except asyncio.CancelledError:
                    if turn_id not in self._primary_cancel_requested:
                        raise
                    primary_error = "primary_cancelled"
                except PrimaryTranscriptionError as exc:
                    primary_error = exc.code
                except Exception:
                    primary_error = "primary_failed"
                if turn_id in self._primary_cancel_requested:
                    primary = None
                    primary_error = "primary_cancelled"
            finally:
                if self._active_primary_request_id == turn_id:
                    self._active_primary_request_id = None
                    self._active_primary_task = None
                    self._active_primary_provider = None

        if primary is not None:
            final_text = primary.text
            source = "faster_whisper_gpu"
            model = {
                "id": primary.model_id,
                "revision": primary.model_revision,
                "device": primary.device,
                "computeType": primary.compute_type,
            }
            timing = {
                "remoteQueueMs": primary.queue_ms,
                "remoteInferenceMs": primary.inference_ms,
                "remoteTotalMs": primary.total_ms,
            }
            language = primary.language
            language_probability = primary.language_probability

        timing["endpointToFinalMs"] = max(
            0,
            round((time.perf_counter() - endpoint_started) * 1_000),
        )
        self._primary_cancel_requested.discard(turn_id)

        if final_text:
            if self._transcript_refiner is not None or self._gemma_config.enabled:
                self._cache_completed_turn(
                    turn_id=turn_id,
                    transcript=final_text,
                    pcm=completed_audio,
                    active_audio_offset=self._active_audio_offset,
                )
            else:
                _wipe_bytearray(completed_audio)
            final_event: dict[str, Any] = {
                "type": "transcript.final",
                "turnId": turn_id,
                "captureId": turn_id,
                "text": final_text,
                "source": source,
                "authority": "endpoint",
                "model": model,
                "timing": timing,
                "acousticObservations": acoustic_observations,
                "refinementAvailable": self._transcript_refiner is not None,
            }
            if language is not None:
                final_event["language"] = language
            if language_probability is not None:
                final_event["languageProbability"] = language_probability
            if vocal_context is not None:
                final_event["vocalContext"] = vocal_context
            if primary_error is not None:
                final_event["fallbackReason"] = primary_error
            if transcription_attempts:
                final_event["transcriptionAttempts"] = transcription_attempts
            self._emit(final_event)
        elif primary_error in _NO_SPEECH_REASONS:
            for operation_id in tuple(self._gemma_jobs):
                self._cancel_gemma(operation_id, "no_speech")
            _wipe_bytearray(completed_audio)
            self._emit(
                {
                    "type": "transcript.no_speech",
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "source": source or "acoustic_gate",
                    "reason": primary_error,
                    "model": model,
                    "timing": timing,
                    "audioEvidence": speech_evidence,
                    "transcriptionAttempts": transcription_attempts,
                    "refinementAvailable": False,
                }
            )
        else:
            _wipe_bytearray(completed_audio)
            cancelled = primary_error in {
                "gemma_transcript_cancelled",
                "primary_cancelled",
            }
            self._emit(
                {
                    "type": ("transcript.primary.cancelled" if cancelled else "error"),
                    "code": (
                        "input.transcription_cancelled"
                        if cancelled
                        else "input.transcription_failed"
                    ),
                    "message": (
                        "Endpoint transcription was cancelled."
                        if cancelled
                        else "The turn ended without a usable endpoint transcript."
                    ),
                    "recoverable": True,
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "source": source,
                    "fallbackReason": primary_error,
                    "timing": timing,
                    "refinementAvailable": False,
                }
            )

    @staticmethod
    def _is_complete_state(state: Any) -> bool:
        return getattr(state, "name", None) == "COMPLETE"

    def _discard_turn(self) -> None:
        _wipe_bytearray(self._turn_audio)
        _wipe_bytearray(self._pre_roll)
        self._active_turn_id = None
        self._active_audio_offset = 0
        self._clear_endpoint_resume_grace()
        self._barge_in_emitted = False
        self._barge_in_observed_bytes = 0
        self._barge_in_energetic_bytes = 0

    def _begin_endpoint_resume_grace(self) -> None:
        self._endpoint_resume_pending = True
        self._endpoint_resume_silence_bytes = 0

    def _clear_endpoint_resume_grace(self) -> None:
        self._endpoint_resume_pending = False
        self._endpoint_resume_silence_bytes = 0

    def _begin_turn(self) -> str:
        if self._active_turn_id is None:
            self._active_turn_id = f"input-capture-{uuid4().hex}"
        return self._active_turn_id

    def _begin_barge_in_confirmation(self, pcm: bytes) -> None:
        self._barge_in_emitted = False
        self._barge_in_observed_bytes = 0
        self._barge_in_energetic_bytes = 0
        onset_guard_bytes = SAMPLE_RATE * SAMPLE_WIDTH_BYTES * 300 // 1_000
        baseline_end = max(
            0,
            len(self._turn_audio) - max(len(pcm), onset_guard_bytes),
        )
        self._barge_in_rms_threshold = _barge_in_rms_threshold(
            self._turn_audio[:baseline_end]
        )
        self._observe_barge_in_confirmation(pcm)

    def _observe_barge_in_confirmation(self, pcm: bytes) -> None:
        if (
            not self._barge_in_eligible
            or self._barge_in_emitted
            or self._active_turn_id is None
        ):
            return
        self._barge_in_observed_bytes += len(pcm)
        if _pcm_rms(pcm) >= self._barge_in_rms_threshold:
            self._barge_in_energetic_bytes += len(pcm)
        if (
            self._barge_in_observed_bytes < BARGE_IN_CONFIRM_BYTES
            or self._barge_in_energetic_bytes < BARGE_IN_MIN_ENERGETIC_BYTES
        ):
            return
        self._barge_in_emitted = True
        self._emit(
            {
                "type": "speech.interrupt",
                "turnId": self._active_turn_id,
                "captureId": self._active_turn_id,
                "detector": "silero_vad",
                "confirmationMs": BARGE_IN_CONFIRM_MS,
            }
        )

    def _append_pre_roll(self, pcm: bytes) -> None:
        self._pre_roll.extend(pcm)
        overflow = len(self._pre_roll) - INPUT_PREROLL_BYTES
        if overflow <= 0:
            return
        overflow -= overflow % SAMPLE_WIDTH_BYTES
        if overflow <= 0:
            return
        self._pre_roll[:overflow] = bytes(overflow)
        del self._pre_roll[:overflow]

    def _cache_completed_turn(
        self,
        *,
        turn_id: str,
        transcript: str,
        pcm: bytearray,
        active_audio_offset: int = 0,
    ) -> None:
        now = time.monotonic()
        existing = self._cached_turns.pop(turn_id, None)
        if existing is not None:
            self._wipe_cached_turn(existing)
        while len(self._cached_turns) >= COMPLETED_TURN_CACHE_LIMIT:
            _old_turn_id, old_turn = self._cached_turns.popitem(last=False)
            self._wipe_cached_turn(old_turn)
        expiry = self._loop.call_later(
            COMPLETED_TURN_CACHE_TTL_SECONDS,
            self._expire_cached_turn,
            turn_id,
            now,
        )
        self._cached_turns[turn_id] = _CachedTurn(
            turn_id=turn_id,
            transcript=transcript,
            pcm=pcm,
            created_monotonic=now,
            expiry=expiry,
            active_audio_offset=max(0, min(active_audio_offset, len(pcm))),
        )

    def _expire_cached_turn(
        self,
        turn_id: str,
        created_monotonic: float,
    ) -> None:
        cached = self._cached_turns.get(turn_id)
        if cached is None or cached.created_monotonic != created_monotonic:
            return
        self._cached_turns.pop(turn_id, None)
        self._wipe_cached_turn(cached)

    def _wipe_cached_turn(self, cached: _CachedTurn) -> None:
        cached.expiry.cancel()
        _wipe_bytearray(cached.pcm)

    def _wipe_cached_turns(self) -> None:
        while self._cached_turns:
            _turn_id, cached = self._cached_turns.popitem(last=False)
            self._wipe_cached_turn(cached)

    async def _request_refinement(
        self,
        turn_id: str,
        *,
        initial_prompt: str | None,
        hotwords: tuple[str, ...],
    ) -> None:
        if self._transcript_refiner is None:
            self._emit_refinement_error(
                turn_id,
                "transcript_refinement_unavailable",
                "The local post-turn transcript supervisor is unavailable.",
            )
            return
        if turn_id in self._refinement_jobs:
            self._emit_refinement_error(
                turn_id,
                "transcript_refinement_in_progress",
                "A refinement request is already running for this turn.",
            )
            return
        cached = self._cached_turns.get(turn_id)
        if cached is None:
            self._emit_refinement_error(
                turn_id,
                "transcript_audio_expired",
                "The turn audio is no longer present in the RAM-only cache.",
            )
            return
        if (
            time.monotonic() - cached.created_monotonic
            >= COMPLETED_TURN_CACHE_TTL_SECONDS
        ):
            self._cached_turns.pop(turn_id, None)
            self._wipe_cached_turn(cached)
            self._emit_refinement_error(
                turn_id,
                "transcript_audio_expired",
                "The turn audio is no longer present in the RAM-only cache.",
            )
            return

        samples = np.frombuffer(cached.pcm, dtype="<i2").copy()
        cancel = threading.Event()
        task = asyncio.create_task(
            self._run_refinement(
                turn_id=turn_id,
                base_text=cached.transcript,
                samples=samples,
                cancel=cancel,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
            )
        )
        self._refinement_jobs[turn_id] = _RefinementJob(
            task=task,
            cancel=cancel,
        )
        refiner = self._transcript_refiner
        self._emit(
            {
                "type": "transcript.refine.started",
                "turnId": turn_id,
                "captureId": turn_id,
                "model": {
                    "id": refiner.model_id,
                    "revision": refiner.model_revision,
                    "device": refiner.device,
                    "computeType": refiner.compute_type,
                },
                "contextHints": {
                    "initialPrompt": initial_prompt is not None,
                    "hotwordCount": len(hotwords),
                },
            }
        )

    def _cancel_refinement(self, turn_id: str) -> None:
        job = self._refinement_jobs.get(turn_id)
        if job is None:
            self._emit_refinement_error(
                turn_id,
                "transcript_refinement_not_running",
                "No refinement request is running for this turn.",
            )
            return
        job.cancel.set()

    async def _run_refinement(
        self,
        *,
        turn_id: str,
        base_text: str,
        samples: np.ndarray,
        cancel: threading.Event,
        initial_prompt: str | None,
        hotwords: tuple[str, ...],
    ) -> None:
        try:
            refiner = self._transcript_refiner
            if refiner is None:
                return
            candidate = await refiner.refine(
                samples,
                cancel=cancel,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
            )
            if cancel.is_set():
                raise RefinementCancelled("transcript refinement was cancelled")
            if not candidate.text:
                self._emit_refinement_error(
                    turn_id,
                    "transcript_refinement_empty",
                    "The transcript supervisor returned no usable text.",
                )
                return
            self._emit(
                {
                    "type": "transcript.refine.candidate",
                    "turnId": turn_id,
                    "captureId": turn_id,
                    "baseText": base_text,
                    "text": candidate.text,
                    "changed": _normalized_transcript(candidate.text)
                    != _normalized_transcript(base_text),
                    "language": candidate.language,
                    "languageProbability": max(
                        0.0,
                        min(1.0, candidate.language_probability),
                    ),
                    "model": {
                        "id": refiner.model_id,
                        "revision": refiner.model_revision,
                        "device": refiner.device,
                        "computeType": refiner.compute_type,
                    },
                }
            )
        except RefinementCancelled:
            self._emit(
                {
                    "type": "transcript.refine.cancelled",
                    "turnId": turn_id,
                    "captureId": turn_id,
                }
            )
        except Exception as exc:
            self._emit_refinement_error(
                turn_id,
                "transcript_refinement_failed",
                f"Local transcript refinement failed: {type(exc).__name__}",
            )
        finally:
            samples.fill(0)
            current = self._refinement_jobs.get(turn_id)
            if current is not None and current.cancel is cancel:
                self._refinement_jobs.pop(turn_id, None)

    def _emit_refinement_error(
        self,
        turn_id: str,
        code: str,
        message: str,
    ) -> None:
        self._emit(
            {
                "type": "transcript.refine.error",
                "turnId": turn_id,
                "captureId": turn_id,
                "code": code,
                "message": message,
                "recoverable": True,
            }
        )

    def _emit(self, event: dict[str, Any]) -> None:
        if not self._closed:
            self._events.put_nowait(event)

    def _emit_threadsafe(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is self._loop:
            self._emit(event)
        else:
            self._loop.call_soon_threadsafe(self._emit, event)


def _normalized_transcript(text: str) -> str:
    return " ".join(text.split()).casefold()


def _pcm_rms(pcm: bytes | bytearray) -> float:
    if not pcm:
        return 0.0
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    try:
        samples /= 32768.0
        return float(math.sqrt(float(np.mean(samples * samples))))
    finally:
        samples.fill(0)


def _barge_in_rms_threshold(pcm: bytes | bytearray) -> float:
    frame_bytes = SAMPLE_RATE * SAMPLE_WIDTH_BYTES * 20 // 1_000
    usable = len(pcm) - (len(pcm) % frame_bytes)
    if usable < frame_bytes:
        return 0.018
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    try:
        samples /= 32768.0
        framed = samples.reshape(-1, frame_bytes // SAMPLE_WIDTH_BYTES)
        frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
        noise_floor = float(np.percentile(frame_rms, 30))
        # Adapt to a steady room sound without making near-field speech
        # ineligible in a moderately noisy room.
        return min(0.08, max(0.018, noise_floor * 2.25))
    finally:
        samples.fill(0)


def _validated_control_id(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or not value.isprintable()
    ):
        raise ValueError(
            f"{label} must be a non-empty string of at most 128 printable characters"
        )
    return value


def _validated_optional_text(
    value: Any,
    label: str,
    maximum_chars: int,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    text = value.strip()
    if not text or len(text) > maximum_chars or not _is_safe_multiline_text(text):
        raise ValueError(
            f"{label} must contain 1 to {maximum_chars} printable characters"
        )
    return text


def _is_safe_multiline_text(value: str) -> bool:
    return all(character.isprintable() or character in "\r\n\t" for character in value)


def _validated_initial_prompt(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("initialPrompt must be a string")
    prompt = value.strip()
    if (
        not prompt
        or len(prompt) > MAX_REFINEMENT_INITIAL_PROMPT_CHARS
        or not prompt.isprintable()
    ):
        raise ValueError(
            "initialPrompt must contain 1 to "
            f"{MAX_REFINEMENT_INITIAL_PROMPT_CHARS} printable characters"
        )
    return prompt


def _validated_hotwords(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("hotwords must be an array of strings")
    if len(value) > MAX_REFINEMENT_HOTWORDS:
        raise ValueError(
            f"hotwords may contain at most {MAX_REFINEMENT_HOTWORDS} entries"
        )
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError("every hotword must be a string")
        hotword = item.strip()
        if (
            not hotword
            or len(hotword) > MAX_REFINEMENT_HOTWORD_CHARS
            or not hotword.isprintable()
        ):
            raise ValueError(
                "each hotword must contain 1 to "
                f"{MAX_REFINEMENT_HOTWORD_CHARS} printable characters"
            )
        key = hotword.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(hotword)
    if (
        sum(len(hotword) for hotword in normalized)
        > MAX_REFINEMENT_HOTWORDS_TOTAL_CHARS
    ):
        raise ValueError(
            "hotwords may contain at most "
            f"{MAX_REFINEMENT_HOTWORDS_TOTAL_CHARS} characters in total"
        )
    return tuple(normalized)


def _wipe_bytearray(buffer: bytearray) -> None:
    if buffer:
        np.frombuffer(buffer, dtype=np.uint8).fill(0)
    buffer.clear()


def _speech_onset_offset(pcm: bytearray, *, fallback: int) -> int:
    """Locate a conservative speech onset inside VAD pre-roll without copying PCM."""

    samples = np.frombuffer(pcm, dtype="<i2")
    frame_samples = SAMPLE_RATE // 100
    frame_count = samples.size // frame_samples
    if frame_count:
        frames = samples[: frame_count * frame_samples].reshape(
            frame_count,
            frame_samples,
        )
        normalized = frames.astype(np.float32) / 32768.0
        frame_rms = np.sqrt(np.mean(np.square(normalized), axis=1))
        try:
            voiced = np.flatnonzero(frame_rms >= 0.01)
            if voiced.size:
                padding_samples = SAMPLE_RATE * 80 // 1_000
                onset_sample = max(
                    0,
                    int(voiced[0]) * frame_samples - padding_samples,
                )
                return onset_sample * SAMPLE_WIDTH_BYTES
        finally:
            normalized.fill(0)
            frame_rms.fill(0)
    return max(0, min(fallback, len(pcm)))


def _transcribable_speech_evidence(
    pcm: bytes | bytearray,
    *,
    active_audio_offset: int,
) -> dict[str, bool | float | int]:
    """Measure coarse speech evidence without retaining or classifying content."""

    bounded_offset = max(0, min(active_audio_offset, len(pcm)))
    bounded_offset -= bounded_offset % SAMPLE_WIDTH_BYTES
    samples = np.frombuffer(pcm, dtype="<i2")
    normalized = samples.astype(np.float32) / 32768.0
    frame_rms: np.ndarray | None = None
    baseline_rms: np.ndarray | None = None
    try:
        offset_samples = bounded_offset // SAMPLE_WIDTH_BYTES
        active = normalized[offset_samples:]
        active_duration_ms = round(active.size * 1_000 / SAMPLE_RATE)
        active_offset_ms = round(offset_samples * 1_000 / SAMPLE_RATE)
        frame_samples = SAMPLE_RATE * TRANSCRIPT_EVIDENCE_FRAME_MS // 1_000
        frame_count = active.size // frame_samples
        if frame_count:
            frames = active[: frame_count * frame_samples].reshape(
                frame_count,
                frame_samples,
            )
            frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        elif active.size:
            frame_rms = np.array(
                [float(np.sqrt(np.mean(np.square(active, dtype=np.float64))))],
                dtype=np.float64,
            )
        else:
            frame_rms = np.array([], dtype=np.float64)

        baseline = normalized[:offset_samples]
        baseline_frame_count = baseline.size // frame_samples
        if baseline_frame_count:
            baseline_frames = baseline[: baseline_frame_count * frame_samples].reshape(
                baseline_frame_count,
                frame_samples,
            )
            baseline_rms = np.sqrt(
                np.mean(
                    np.square(baseline_frames, dtype=np.float64),
                    axis=1,
                )
            )
            noise_floor = float(np.percentile(baseline_rms, 70))
        else:
            baseline_rms = np.array([], dtype=np.float64)
            noise_floor = 0.0

        threshold = min(
            0.08,
            max(MIN_TRANSCRIBABLE_RMS, noise_floor * 2.25),
        )
        energetic_frames = int(np.count_nonzero(frame_rms >= threshold))
        energetic_duration_ms = energetic_frames * TRANSCRIPT_EVIDENCE_FRAME_MS
        relative_loudness = (
            float(np.sqrt(np.mean(np.square(active, dtype=np.float64))))
            if active.size
            else 0.0
        )
        eligible = bool(
            active_duration_ms >= MIN_TRANSCRIBABLE_ACTIVE_MS
            and energetic_duration_ms >= MIN_TRANSCRIBABLE_ENERGETIC_MS
            and frame_rms.size
            and float(np.max(frame_rms)) >= threshold
        )
        return {
            "eligible": eligible,
            "activeOffsetMs": max(0, active_offset_ms),
            "activeDurationMs": max(0, active_duration_ms),
            "energeticDurationMs": max(0, energetic_duration_ms),
            "relativeLoudness": round(
                min(1.0, max(0.0, relative_loudness)),
                4,
            ),
            "energeticThreshold": round(threshold, 4),
        }
    finally:
        normalized.fill(0)
        if frame_rms is not None:
            frame_rms.fill(0)
        if baseline_rms is not None:
            baseline_rms.fill(0)


def _transcript_matches_audio_evidence(
    text: str,
    evidence: dict[str, bool | float | int],
) -> bool:
    """Reject only outputs that cannot fit the measured energetic audio."""

    word_count = len(text.split())
    if word_count <= 1:
        return True
    energetic_duration_ms = int(max(0, int(evidence.get("energeticDurationMs") or 0)))
    plausible_words = max(
        1,
        math.ceil(
            energetic_duration_ms * MAX_TRANSCRIPT_WORDS_PER_ENERGETIC_SECOND / 1_000
        )
        + TRANSCRIPT_WORD_SLACK,
    )
    return word_count <= plausible_words


def _bounded_acoustic_observations(
    pcm: bytes | bytearray,
) -> dict[str, float | int]:
    """Compute low-level, non-emotion utterance features from RAM-only PCM."""

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    normalized: np.ndarray | None = None
    frame_rms: np.ndarray | None = None
    voiced: np.ndarray | None = None
    voiced_indices: np.ndarray | None = None
    try:
        duration_ms = min(
            300_000,
            round(samples.size * 1_000 / SAMPLE_RATE),
        )
        if samples.size == 0:
            return {
                "durationMs": 0,
                "relativeLoudness": 0.0,
                "voicedFraction": 0.0,
                "pauseDensity": 0.0,
            }

        normalized = samples / 32768.0
        rms = float(np.sqrt(np.mean(np.square(normalized, dtype=np.float64))))

        frame_samples = SAMPLE_RATE // 50
        frame_count = samples.size // frame_samples
        if frame_count == 0:
            frame_rms = np.array([rms], dtype=np.float64)
        else:
            framed = normalized[: frame_count * frame_samples].reshape(
                frame_count,
                frame_samples,
            )
            frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))

        noise_floor = float(np.percentile(frame_rms, 20))
        voiced_threshold = min(0.05, max(0.012, noise_floor * 2.5))
        voiced = frame_rms >= voiced_threshold
        voiced_fraction = float(np.mean(voiced)) if voiced.size else 0.0

        pause_count = 0
        voiced_indices = np.flatnonzero(voiced)
        if voiced_indices.size >= 2:
            interior = voiced[voiced_indices[0] : voiced_indices[-1] + 1]
            minimum_pause_frames = 10
            silence_run = 0
            for is_voiced in interior:
                if is_voiced:
                    if silence_run >= minimum_pause_frames:
                        pause_count += 1
                    silence_run = 0
                else:
                    silence_run += 1

        duration_seconds = max(samples.size / SAMPLE_RATE, 0.001)
        pause_density = min(10.0, pause_count / duration_seconds)
        return {
            "durationMs": duration_ms,
            "relativeLoudness": round(min(1.0, max(0.0, rms)), 4),
            "voicedFraction": round(min(1.0, max(0.0, voiced_fraction)), 4),
            "pauseDensity": round(pause_density, 4),
        }
    finally:
        samples.fill(0)
        if normalized is not None:
            normalized.fill(0)
        if frame_rms is not None:
            frame_rms.fill(0)
        if voiced is not None:
            voiced.fill(False)
        if voiced_indices is not None:
            voiced_indices.fill(0)
