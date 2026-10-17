from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from typing import Any

import pytest

from maya.contracts import ProviderEvent
from maya.delivery import DeliveryPlan
from maya.generation import TextGenerationService, VoiceSpeculationCandidate
from maya.local_voice import LocalVoiceConnection, SpeculativePCM
from maya.voice_speculation import PCMByteReplay, ProviderEventReplay


def _spoken_envelope(text: str) -> str:
    return (
        "<MAYA_DELIVERY_V3>"
        + json.dumps(
            DeliveryPlan.neutral().as_dict(),
            separators=(",", ":"),
        )
        + "</MAYA_DELIVERY_V3>"
        + text
    )


class _DeepSeekAuthor:
    configured = True

    def __init__(self, answers: list[str]) -> None:
        self.brain = self
        self.answers = list(answers)
        self.calls = 0
        self.options: list[dict[str, Any]] = []

    async def stream(self, _messages, **options):
        self.calls += 1
        self.options.append(options)
        answer = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        yield ProviderEvent(
            type="text_delta",
            data={"text": _spoken_envelope(answer)},
        )
        yield ProviderEvent(
            type="complete",
            data={"finishReason": "stop"},
        )


class _BlockingDeepSeekAuthor:
    configured = True

    def __init__(self) -> None:
        self.brain = self
        self.calls = 0
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream(self, _messages, **_options):
        self.calls += 1
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.closed.set()
        if False:  # pragma: no cover - makes this an async generator
            yield ProviderEvent(type="complete", data={})


class _RecordingBrowser:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.audio: list[bytes] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)

    async def send_bytes(self, payload: bytes) -> None:
        self.audio.append(payload)


async def _wait_for_candidate(
    candidate: VoiceSpeculationCandidate,
) -> None:
    assert candidate.replay is not None
    for _ in range(100):
        if candidate.replay.terminal:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("speculative provider stream did not terminate")


def _artifact_counts(runtime, session_id: str) -> dict[str, int]:
    with runtime.database.connect() as database:
        return {
            "turns": int(
                database.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM transcript_turns
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()["count"]
            ),
            "jobs": int(
                database.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM text_generation_jobs
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()["count"]
            ),
            "calls": int(
                database.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM voice_calls
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()["count"]
            ),
            "spans": int(
                database.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM voice_audio_spans AS span
                    JOIN voice_calls AS call ON call.id = span.voice_call_id
                    WHERE call.session_id = ?
                    """,
                    (session_id,),
                ).fetchone()["count"]
            ),
        }


@pytest.mark.asyncio
async def test_exact_endpoint_match_adopts_same_deepseek_stream(
    runtime,
) -> None:
    author = _DeepSeekAuthor(
        ["The exact speculative answer remains the final answer."]
    )
    runtime.conversation_agents["deepseek"] = author
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    basis = "Use this exact cumulative stable transcript."

    candidate = service.start_voice_speculation(
        session["id"],
        basis,
        capture_id="capture-exact",
        capture_serial=1,
    )
    assert candidate is not None
    await _wait_for_candidate(candidate)

    assert author.calls == 1
    assert _artifact_counts(runtime, session["id"]) == {
        "turns": 0,
        "jobs": 0,
        "calls": 0,
        "spans": 0,
    }

    job = service.create(
        session["id"],
        basis,
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    assert service.adopt_voice_speculation(job["id"], candidate) is True
    await service.run(job["id"])

    completed = service.get(job["id"])
    assert completed["status"] == "complete"
    assert completed["partialText"] == (
        "The exact speculative answer remains the final answer."
    )
    assert author.calls == 1
    assert author.options[0]["usage_purpose"] == (
        "voice_speculative_conversation"
    )
    with runtime.database.connect() as database:
        disclosures = database.execute(
            """
            SELECT purpose
            FROM external_disclosures
            WHERE session_id = ? AND provider = 'deepseek'
            ORDER BY created_at
            """,
            (session["id"],),
        ).fetchall()
    assert [row["purpose"] for row in disclosures] == [
        "voice_speculative_conversation"
    ]


@pytest.mark.asyncio
async def test_mismatch_discards_candidate_and_runs_normal_deepseek(
    runtime,
) -> None:
    runtime.settings.brain_mode = "deepseek"
    author = _DeepSeekAuthor(
        [
            "This hidden candidate must not become canonical.",
            "This is the answer to the corrected final transcript.",
        ]
    )
    runtime.conversation_agents["deepseek"] = author
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    candidate = service.start_voice_speculation(
        session["id"],
        "The user asked for the first thing.",
        capture_id="capture-mismatch",
        capture_serial=4,
    )
    assert candidate is not None
    await _wait_for_candidate(candidate)

    job = service.create(
        session["id"],
        "The user asked for the corrected thing.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    assert service.adopt_voice_speculation(job["id"], candidate) is False
    candidate.discard("transcript_mismatch")
    await service.run(job["id"])

    completed = service.get(job["id"])
    assert completed["partialText"] == (
        "This is the answer to the corrected final transcript."
    )
    assert "hidden candidate" not in completed["partialText"]
    assert author.calls == 2
    with runtime.database.connect() as database:
        disclosures = database.execute(
            """
            SELECT purpose
            FROM external_disclosures
            WHERE session_id = ? AND provider = 'deepseek'
            ORDER BY created_at
            """,
            (session["id"],),
        ).fetchall()
    assert [row["purpose"] for row in disclosures] == [
        "voice_speculative_conversation",
        "conversation",
    ]


@pytest.mark.asyncio
async def test_context_change_rejects_exact_text_candidate(runtime) -> None:
    author = _DeepSeekAuthor(
        [
            "This answer belongs to the old context.",
            "This answer belongs to the updated context.",
        ]
    )
    runtime.conversation_agents["deepseek"] = author
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    basis = "The endpoint text itself will remain exact."
    candidate = service.start_voice_speculation(
        session["id"],
        basis,
        capture_id="capture-context-change",
        capture_serial=1,
    )
    assert candidate is not None
    await _wait_for_candidate(candidate)

    runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "This new canonical turn changes the authoring context.",
    )
    job = service.create(
        session["id"],
        basis,
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )

    assert service.adopt_voice_speculation(job["id"], candidate) is False
    assert candidate.adoption_failure_reason == "endpoint_context_changed"
    candidate.discard("endpoint_context_changed")
    assert candidate.replay is not None
    await candidate.replay.wait_closed()
    await service.run(job["id"])

    completed = service.get(job["id"])
    assert completed["status"] == "complete"
    assert completed["partialText"] == (
        "This answer belongs to the updated context."
    )
    assert author.calls == 2


@pytest.mark.asyncio
async def test_response_setup_failure_terminalizes_adopted_job_and_stream(
    runtime,
    monkeypatch,
) -> None:
    author = _BlockingDeepSeekAuthor()
    runtime.conversation_agents["deepseek"] = author
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    basis = "Keep this speculative request in flight."
    candidate = service.start_voice_speculation(
        session["id"],
        basis,
        capture_id="capture-setup-failure",
        capture_serial=1,
    )
    assert candidate is not None
    await asyncio.wait_for(author.started.wait(), timeout=1)

    browser = _RecordingBrowser()
    connection = LocalVoiceConnection(runtime, browser, service)
    connection._configure_session({"sessionId": session["id"]})
    created_job_ids: list[str] = []
    original_create = service.create

    def capture_create(*args, **kwargs):
        job = original_create(*args, **kwargs)
        created_job_ids.append(str(job["id"]))
        return job

    def fail_voice_call(**_kwargs):
        raise RuntimeError("injected voice-call setup failure")

    async def ignore_error(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(service, "create", capture_create)
    monkeypatch.setattr(connection, "_open_voice_call", fail_voice_call)
    monkeypatch.setattr(connection, "_safe_error", ignore_error)
    monkeypatch.setattr(
        connection,
        "_schedule_browser_event",
        lambda _event: None,
    )

    await connection._respond(
        basis,
        epoch=connection.epoch,
        acoustic_observations={},
        capture_id="capture-setup-failure",
        speculation=candidate,
    )

    assert len(created_job_ids) == 1
    job = service.get(created_job_ids[0])
    assert job["status"] == "cancelled"
    assert job["finishReason"] == "user_cancelled"
    assert created_job_ids[0] not in service._voice_speculations
    assert candidate.replay is not None
    assert candidate.replay.cancelled is True
    await asyncio.wait_for(author.closed.wait(), timeout=1)


@pytest.mark.parametrize(
    "error_code",
    ["input.empty_transcript", "input.transcription_failed"],
)
@pytest.mark.asyncio
async def test_empty_transcript_error_cancels_hidden_speculation(
    runtime,
    monkeypatch,
    error_code,
) -> None:
    source_started = asyncio.Event()
    source_closed = asyncio.Event()

    async def source() -> AsyncIterator[ProviderEvent]:
        source_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            source_closed.set()
        if False:  # pragma: no cover - makes this an async generator
            yield ProviderEvent(type="complete", data={})

    replay = ProviderEventReplay(source())
    replay.start()
    await asyncio.wait_for(source_started.wait(), timeout=1)
    candidate = VoiceSpeculationCandidate(
        operation_id="spec-empty",
        session_id="session",
        capture_id="capture-empty",
        capture_serial=1,
        basis_text="Stable text that never received a final transcript.",
        compiled={},
        request_fingerprint="fingerprint",
        started_at="now",
        started_monotonic=0.0,
        replay=replay,
    )
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    candidate.session_id = session["id"]
    connection = LocalVoiceConnection(
        runtime,
        _RecordingBrowser(),
        service,
    )
    connection._configure_session({"sessionId": session["id"]})
    connection._voice_speculation_candidate = candidate
    connection._current_capture_id = "capture-empty"
    connection._input_capture_serial = 1
    connection._input_turn_active = True
    connection._cancel_input_turn = True
    connection._input_capture_started_monotonic["capture-empty"] = 1.0

    class _InputSocket:
        def __aiter__(self):
            async def events():
                yield json.dumps(
                    {
                        "type": "error",
                        "code": error_code,
                        "captureId": "capture-empty",
                    }
                )

            return events()

    connection._input_socket = _InputSocket()
    monkeypatch.setattr(
        connection,
        "_schedule_browser_event",
        lambda _event: None,
    )

    await connection._input_loop()

    assert connection._voice_speculation_candidate is None
    assert replay.cancelled is True
    assert connection._input_turn_active is False
    assert connection._cancel_input_turn is False
    assert "capture-empty" not in connection._input_capture_started_monotonic
    await asyncio.wait_for(source_closed.wait(), timeout=1)


@pytest.mark.asyncio
async def test_speculative_pcm_error_before_first_chunk_falls_back_to_live_qwen(
    runtime,
    monkeypatch,
) -> None:
    source_started = asyncio.Event()
    release_error = asyncio.Event()

    async def failing_pcm() -> AsyncIterator[bytes]:
        source_started.set()
        await release_error.wait()
        raise RuntimeError("speculative Qwen failed before PCM")
        if False:  # pragma: no cover - makes this an async generator
            yield b""

    replay = PCMByteReplay(failing_pcm(), max_buffer_bytes=1024)
    replay.start()
    await asyncio.wait_for(source_started.wait(), timeout=1)
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    browser = _RecordingBrowser()
    connection = LocalVoiceConnection(runtime, browser, service)
    connection._configure_session({"sessionId": session["id"]})
    connection.epoch = 1
    connection._voice_speculation_pcm = SpeculativePCM(
        operation_id="spec-pcm-failure",
        text="The canonical first clause. ",
        text_start=0,
        delivery_plan=DeliveryPlan.neutral(),
        replay=replay,
    )
    spoken: list[dict[str, Any]] = []

    async def record_live_qwen(**kwargs):
        spoken.append(kwargs)
        return None

    monkeypatch.setattr(connection, "_speak_script", record_live_qwen)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.create_task(
        connection._speech_queue_loop(
            queue,
            preamble_play_task=None,
            epoch=1,
        )
    )
    await queue.put(
        {
            "speculationOperationId": "spec-pcm-failure",
            "turnId": "turn",
            "text": "The canonical first clause. ",
            "textStart": 0,
            "events": [],
            "delivery": DeliveryPlan.neutral(),
            "authorityRole": "authoritative_answer",
        }
    )
    await asyncio.sleep(0)
    release_error.set()
    await queue.put(None)
    await asyncio.wait_for(loop, timeout=1)

    assert len(spoken) == 1
    assert spoken[0]["text"] == "The canonical first clause. "
    assert browser.events == []
    assert browser.audio == []
    assert replay.error is not None


@pytest.mark.asyncio
async def test_speculation_context_compile_does_not_block_event_loop(
    runtime,
    monkeypatch,
) -> None:
    author = _DeepSeekAuthor(["The provider starts after compilation."])
    runtime.conversation_agents["deepseek"] = author
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    compile_started = threading.Event()
    release_compile = threading.Event()
    compile_finished = threading.Event()
    original_compile = runtime.context.compile

    def slow_compile(*args, **kwargs):
        compile_started.set()
        release_compile.wait(timeout=1)
        compiled = original_compile(*args, **kwargs)
        compile_finished.set()
        return compiled

    monkeypatch.setattr(runtime.context, "compile", slow_compile)
    task = asyncio.create_task(
        service.start_voice_speculation_async(
            session["id"],
            "Compile this speculative request away from the input loop.",
            capture_id="capture-off-loop",
            capture_serial=1,
        )
    )
    try:
        for _ in range(100):
            if compile_started.is_set():
                break
            await asyncio.sleep(0.005)
        assert compile_started.is_set()

        ticked = asyncio.Event()

        async def heartbeat() -> None:
            await asyncio.sleep(0)
            ticked.set()

        await asyncio.wait_for(heartbeat(), timeout=0.1)
        assert ticked.is_set()
        assert compile_finished.is_set() is False
    finally:
        release_compile.set()

    candidate = await asyncio.wait_for(task, timeout=2)
    assert candidate is not None
    assert candidate.replay is not None
    await candidate.replay.wait_closed()


@pytest.mark.asyncio
async def test_cancel_voice_speculation_waits_for_provider_to_close(
    runtime,
) -> None:
    source_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    allow_close = asyncio.Event()
    source_closed = asyncio.Event()

    async def cancellation_resistant_source() -> AsyncIterator[ProviderEvent]:
        source_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await allow_close.wait()
        finally:
            source_closed.set()
        if False:  # pragma: no cover - makes this an async generator
            yield ProviderEvent(type="complete", data={})

    replay = ProviderEventReplay(cancellation_resistant_source())
    replay.start()
    await asyncio.wait_for(source_started.wait(), timeout=1)
    candidate = VoiceSpeculationCandidate(
        operation_id="spec-cancellation-wait",
        session_id="session",
        capture_id="capture",
        capture_serial=1,
        basis_text="Wait for provider cleanup.",
        compiled={},
        request_fingerprint="fingerprint",
        started_at="now",
        started_monotonic=0.0,
        replay=replay,
    )
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    candidate.session_id = session["id"]
    connection = LocalVoiceConnection(
        runtime,
        _RecordingBrowser(),
        service,
    )
    connection._configure_session({"sessionId": session["id"]})
    connection._voice_speculation_candidate = candidate

    cancellation = asyncio.create_task(
        connection._cancel_voice_speculation(reason="test_cancel")
    )
    await asyncio.wait_for(cancellation_seen.wait(), timeout=1)
    await asyncio.sleep(0)
    assert cancellation.done() is False

    allow_close.set()
    await asyncio.wait_for(cancellation, timeout=1)
    assert source_closed.is_set()
    assert replay.cancelled is True


@pytest.mark.asyncio
async def test_rapid_barge_then_final_terminalizes_old_job_before_create(
    runtime,
) -> None:
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    connection = LocalVoiceConnection(
        runtime,
        _RecordingBrowser(),
        service,
    )
    connection._configure_session({"sessionId": session["id"]})
    old_job = service.create(
        session["id"],
        "This queued response is interrupted by a barge-in.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    connection._generation_job_id = str(old_job["id"])

    await connection._cancel_current(reason="user_barge_in", notify=False)

    assert service.get(old_job["id"])["status"] == "cancelled"
    new_job = service.create(
        session["id"],
        "This final transcript arrives immediately after the barge-in.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    assert new_job["status"] == "queued"
    service.cancel(new_job["id"])
    await service.run(new_job["id"])


@pytest.mark.parametrize(
    ("final_text", "expected"),
    [
        ("Same text.", True),
        (" Same text. ", True),
        ("same text.", False),
        ("Same  text.", False),
        ("Same text", False),
        ("Same text. Added", False),
    ],
)
def test_endpoint_match_is_exact_after_outer_trim(
    final_text: str,
    expected: bool,
) -> None:
    candidate = VoiceSpeculationCandidate(
        operation_id="spec",
        session_id="session",
        capture_id="capture",
        capture_serial=3,
        basis_text="Same text.",
        compiled={},
        request_fingerprint="fingerprint",
        started_at="now",
        started_monotonic=0.0,
    )
    assert (
        candidate.exact_endpoint_match(
            session_id="session",
            capture_id="capture",
            capture_serial=3,
            final_text=final_text,
        )
        is expected
    )


@pytest.mark.asyncio
async def test_qwen_pcm_is_hidden_until_exact_release(
    runtime,
    monkeypatch,
) -> None:
    author = _DeepSeekAuthor(
        ["First clause. Second clause remains in the same answer."]
    )

    class _Qwen:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def stream_pcm(self, text: str, **_options):
            self.calls.append(text)
            yield b"\x01\x00" * 16
            yield b"\x02\x00" * 16

    class _Browser:
        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []
            self.audio: list[bytes] = []

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.events.append(payload)

        async def send_bytes(self, payload: bytes) -> None:
            self.audio.append(payload)

    runtime.conversation_agents["deepseek"] = author
    qwen = _Qwen()
    runtime.speech_synthesizer = qwen
    service = TextGenerationService(runtime)
    session = runtime.sessions.start(
        runtime.identity.active()["contentHash"]
    )
    candidate = service.start_voice_speculation(
        session["id"],
        "Prepare one exact answer.",
        capture_id="capture-pcm",
        capture_serial=2,
    )
    assert candidate is not None
    await _wait_for_candidate(candidate)

    browser = _Browser()
    connection = LocalVoiceConnection(runtime, browser, service)
    connection._configure_session({"sessionId": session["id"]})
    connection._voice_speculation_candidate = candidate
    await connection._watch_voice_speculation_for_tts(candidate)
    for _ in range(100):
        cache = connection._voice_speculation_pcm
        if cache is not None and cache.replay.terminal:
            break
        await asyncio.sleep(0.01)
    cache = connection._voice_speculation_pcm
    assert cache is not None
    assert qwen.calls == ["First clause. "]
    assert browser.events == []
    assert browser.audio == []
    assert _artifact_counts(runtime, session["id"]) == {
        "turns": 0,
        "jobs": 0,
        "calls": 0,
        "spans": 0,
    }

    claimed = await connection._take_speculative_pcm_for_item(
        {
            "speculationOperationId": candidate.operation_id,
            "turnId": "turn",
            "text": "First clause. ",
            "textStart": 0,
            "events": [],
            "delivery": DeliveryPlan.neutral(),
        }
    )
    assert claimed is cache
    connection.voice_call_id = "call"
    connection.epoch = 1
    monkeypatch.setattr(
        connection,
        "_record_audio_span",
        lambda _fragment: None,
    )
    monkeypatch.setattr(
        connection,
        "_update_voice_call",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        connection,
        "_mark_first_audio",
        lambda: None,
    )
    monkeypatch.setattr(
        connection,
        "_record_outbound_event",
        lambda _event: None,
    )

    await connection._stream_speculative_pcm_fragment(
        turn_id="turn",
        cache=claimed,
        epoch=1,
        authority_role="authoritative_answer",
    )

    assert qwen.calls == ["First clause. "]
    assert browser.audio == [
        b"\x01\x00" * 16,
        b"\x02\x00" * 16,
    ]
    assert browser.events[0]["type"] == "audio.start"
    assert browser.events[-1]["type"] == "audio.done"
    assert claimed.replay.buffered_byte_count == 0
