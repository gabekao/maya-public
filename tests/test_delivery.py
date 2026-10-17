from __future__ import annotations

import asyncio
import json

import pytest

from maya.contracts import ProviderEvent
from maya.delivery import (
    BREAK_DURATIONS_MS,
    DELIVERY_TAG_CLOSE,
    DELIVERY_TAG_OPEN,
    LEGACY_DELIVERY_TAG_CLOSE,
    LEGACY_DELIVERY_TAG_OPEN,
    DeliveryEnvelopeParser,
    DeliveryPlan,
)
from maya.generation import TextGenerationService
from maya.local_voice import (
    AudioFragment,
    LocalVoiceConnection,
    RenderedAudioFragment,
    _fade_out_pcm,
    _next_clause_end,
    _silence_pcm,
)


def _envelope(plan: dict[str, object], text: str = "Spoken words.") -> str:
    return (
        DELIVERY_TAG_OPEN
        + json.dumps(plan, separators=(",", ":"))
        + DELIVERY_TAG_CLOSE
        + text
    )


def _valid_plan() -> dict[str, object]:
    return {
        "stance": "warm",
        "pace": "brisk",
        "energy": 3,
        "warmth": 4,
        "tension": 0,
        "pauses": "light",
    }


def test_delivery_parser_marks_a_complete_valid_envelope_as_authored() -> None:
    parser = DeliveryEnvelopeParser()

    assert parser.feed(_envelope(_valid_plan())) == "Spoken words."
    assert parser.delivery_plan_authored is True
    assert parser.delivery_plan_source == "deepseek"
    assert parser.deepseek_header_valid is True
    assert parser.plan.stance == "warm"
    assert parser.plan.pace == "brisk"


def test_delivery_parser_marks_missing_or_malformed_envelopes_as_fallback() -> None:
    missing = DeliveryEnvelopeParser()
    malformed = DeliveryEnvelopeParser()

    assert missing.feed("Spoken without an envelope.") == (
        "Spoken without an envelope."
    )
    assert missing.delivery_plan_authored is False
    assert missing.delivery_plan_source == "neutral_deadline"
    assert missing.deepseek_header_valid is False
    assert (
        malformed.feed(
            DELIVERY_TAG_OPEN + "{not-json}" + DELIVERY_TAG_CLOSE + "Still spoken."
        )
        == "Still spoken."
    )
    assert malformed.delivery_plan_authored is False
    assert malformed.delivery_plan_source == "neutral_deadline"
    assert malformed.deepseek_header_valid is False


def test_required_delivery_envelope_quarantines_a_provider_rationale() -> None:
    parser = DeliveryEnvelopeParser(require_envelope=True)
    chunks = [
        'The user said "Ready." Let me respond warmly.\n\n',
        _envelope(_valid_plan(), "There it is."),
    ]

    visible = "".join(parser.feed(chunk) for chunk in chunks) + parser.finish()

    assert visible == "There it is."
    assert parser.discarded_preamble.startswith('The user said "Ready."')
    assert parser.output_contract_invalid is False


def test_required_delivery_envelope_withholds_an_unframed_response() -> None:
    parser = DeliveryEnvelopeParser(require_envelope=True)

    assert parser.feed("Private rationale.\n\nVisible-looking answer.") == ""
    assert parser.finish() == ""
    assert parser.output_contract_invalid is True
    assert "Private rationale" in parser.discarded_preamble


def test_delivery_parser_uses_neutral_fallback_for_an_incomplete_plan() -> None:
    parser = DeliveryEnvelopeParser()
    partial = _valid_plan()
    del partial["tension"]

    assert parser.feed(_envelope(partial)) == "Spoken words."
    assert parser.delivery_plan_authored is False
    assert parser.delivery_plan_source == "neutral_deadline"
    assert parser.deepseek_header_valid is False
    assert parser.plan.stance == "neutral"
    assert parser.plan.tension == 1


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            DELIVERY_TAG_OPEN + json.dumps(_valid_plan()) + "Exact prose.",
            "Exact prose.",
        ),
        (
            DELIVERY_TAG_OPEN + "{malformed header\n\nExact prose.",
            "Exact prose.",
        ),
        (
            DELIVERY_TAG_OPEN + "{not-json}Exact prose.",
            "Exact prose.",
        ),
        (
            DELIVERY_TAG_OPEN + '{"stance":"warm","pace":"natural"Exact prose.',
            "Exact prose.",
        ),
    ],
)
def test_delivery_parser_recovers_prose_without_leaking_an_incomplete_header(
    payload: str,
    expected: str,
) -> None:
    parser = DeliveryEnvelopeParser()

    visible = parser.feed(payload) + parser.finish()
    assert visible == expected
    assert parser.plan == DeliveryPlan.neutral()
    assert parser.delivery_plan_source == "neutral_deadline"
    assert parser.deepseek_header_valid is False
    assert "MAYA_DELIVERY" not in visible


def test_delivery_parser_deadline_keeps_late_header_control_bytes_hidden() -> None:
    parser = DeliveryEnvelopeParser(header_timeout_seconds=0)
    plan_json = json.dumps(_valid_plan(), separators=(",", ":"))

    assert parser.feed(DELIVERY_TAG_OPEN + plan_json[:20]) == ""
    assert parser.expire_header() == ""

    visible = parser.feed(plan_json[20:] + DELIVERY_TAG_CLOSE + "Exact late prose.")
    visible += parser.finish()

    assert visible == "Exact late prose."
    assert parser.plan == DeliveryPlan.neutral()
    assert parser.delivery_plan_source == "neutral_deadline"
    assert parser.deepseek_header_valid is False
    assert "MAYA_DELIVERY" not in visible


def test_v3_breaks_parse_across_chunks_without_control_leakage() -> None:
    parser = DeliveryEnvelopeParser()
    chunks = [
        DELIVERY_TAG_OPEN[:9],
        DELIVERY_TAG_OPEN[9:] + json.dumps(_valid_plan())[:14],
        json.dumps(_valid_plan())[14:] + DELIVERY_TAG_CLOSE + "I—",
        "I think<MAYA_BR",
        'EAK kind="restart"/> this...',
        '<MAYA_BREAK kind="held"/> works.',
    ]

    visible = "".join(parser.feed(chunk) for chunk in chunks) + parser.finish()
    events = parser.all_performance_events(visible)

    assert visible == "I—I think this... works."
    assert "MAYA_" not in visible
    assert [event["kind"] for event in events] == [
        "restart",
        "held",
    ]
    assert [event["durationMs"] for event in events] == [100, 700]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            _envelope(_valid_plan(), "Before ")
            + LEGACY_DELIVERY_TAG_OPEN
            + '{"secret":"duplicate-v2"}'
            + LEGACY_DELIVERY_TAG_CLOSE
            + "after.",
            "Before after.",
        ),
        (
            "Lead "
            + DELIVERY_TAG_OPEN
            + '{"secret":"misplaced-v3"}'
            + DELIVERY_TAG_CLOSE
            + "tail.",
            "Lead tail.",
        ),
        (
            _envelope(_valid_plan(), "A")
            + DELIVERY_TAG_OPEN
            + '{"outer":true}'
            + LEGACY_DELIVERY_TAG_OPEN
            + '{"inner":true}'
            + LEGACY_DELIVERY_TAG_CLOSE
            + "still-hidden"
            + DELIVERY_TAG_CLOSE
            + "B",
            "AB",
        ),
        (
            "A" + DELIVERY_TAG_CLOSE + "B</MAYA_BREAK>C<MAYA_UNKNOWN",
            "ABC",
        ),
        (
            "Visible " + DELIVERY_TAG_OPEN + '{"secret":"dangling-envelope"}',
            "Visible ",
        ),
        (
            'A<maya_delivery_v3>{"secret":"lowercase"}</maya_delivery_v3>'
            'B<maya_break kind="held"/>C',
            "ABC",
        ),
        (
            'A<MAYA_DELIVERY_V4>{"secret":"future-version"}'
            '</MAYA_DELIVERY_V4>B<MAYA BREAK kind="held"/>C',
            "ABC",
        ),
        (
            'A<MAYA DELIVERY>{"secret":"space-separated"}</MAYA DELIVERY>B',
            "AB",
        ),
        (
            'A<MAYA-DELIVERY-V4>{"secret":"hyphenated"}</MAYA-DELIVERY-V4>B',
            "AB",
        ),
    ],
)
def test_delivery_parser_never_leaks_misplaced_controls_across_adversarial_chunks(
    payload: str,
    expected: str,
) -> None:
    parser = DeliveryEnvelopeParser()

    visible = "".join(parser.feed(character) for character in payload)
    visible += parser.finish()

    assert visible == expected
    assert "secret" not in visible
    assert "MAYA_" not in visible


def test_stacked_break_controls_fall_back_to_one_bounded_event() -> None:
    parser = DeliveryEnvelopeParser()
    visible = parser.feed(
        _envelope(
            _valid_plan(),
            'A<MAYA_BREAK kind="beat"/><MAYA_BREAK kind="held"/>B',
        )
    )

    assert visible == "AB"
    assert [event["kind"] for event in parser.performance_events] == ["beat"]


def test_exact_break_pcm_counts_and_restart_fade() -> None:
    for _kind, duration_ms in BREAK_DURATIONS_MS.items():
        silence = _silence_pcm(duration_ms, sample_rate=24_000)
        assert len(silence) // 2 == round(24_000 * duration_ms / 1000)
        assert set(silence) <= {0}

    source = (20_000).to_bytes(2, "little", signed=True) * 1_000
    faded = _fade_out_pcm(
        source,
        sample_rate=24_000,
        milliseconds=10,
    )
    assert len(faded) == len(source)
    assert int.from_bytes(faded[-2:], "little", signed=True) == 0


def test_clause_flush_prefers_sentences_then_bounded_word_boundaries() -> None:
    text = "A complete thought. A second thought is still arriving"
    assert _next_clause_end(text, 0, terminal=False) == len("A complete thought. ")
    assert _next_clause_end("A complete thought.", 0, terminal=False) is None
    assert _next_clause_end("A complete thought. ", 0, terminal=False) is None
    assert _next_clause_end("A complete thought.", 0, terminal=True) == len(
        "A complete thought."
    )
    long_clause = "word " * 80
    boundary = _next_clause_end(long_clause, 0, terminal=False)
    assert boundary is not None
    assert 120 <= boundary <= 280
    assert long_clause[boundary - 1].isspace()


def test_clause_lookahead_waits_for_a_hidden_break_after_sentence_tail() -> None:
    parser = DeliveryEnvelopeParser()
    visible = parser.feed(_envelope(_valid_plan(), "Let me think."))

    assert _next_clause_end(visible, 0, terminal=False) is None
    visible += parser.feed('<MAYA_BREAK kind="beat"/>')
    assert _next_clause_end(visible, 0, terminal=False) is None

    visible += parser.feed(" Okay.")
    boundary = _next_clause_end(visible, 0, terminal=False)
    event = parser.performance_events[0]

    assert boundary == len("Let me think. ")
    assert event["kind"] == "beat"
    assert event["anchor"] <= boundary


def test_long_clause_lookahead_waits_for_a_hidden_break_at_the_tail() -> None:
    text = ("x" * 278) + ", "

    assert len(text) == 280
    assert _next_clause_end(text, 0, terminal=False) is None
    assert _next_clause_end(text + "next", 0, terminal=False) == 280


def test_silence_playback_does_not_advance_transcript_heard_through() -> None:
    connection = object.__new__(LocalVoiceConnection)
    spoken = AudioFragment(
        fragment_id="spoken",
        voice_call_id="call",
        turn_id="turn",
        text="hello",
        epoch=1,
        text_start=0,
        text_end=5,
        total_samples=100,
        played_samples=40,
    )
    silence = AudioFragment(
        fragment_id="silence",
        voice_call_id="call",
        turn_id="turn",
        text="",
        epoch=1,
        text_start=5,
        text_end=5,
        performance_kind="beat",
        total_samples=7_680,
        played_samples=7_680,
    )
    connection._fragments = {"spoken": spoken, "silence": silence}

    assert connection._heard_through_for_turn("turn") == 2


def test_truncated_audio_never_claims_an_unheard_text_suffix() -> None:
    connection = object.__new__(LocalVoiceConnection)
    rendered = AudioFragment(
        fragment_id="rendered",
        voice_call_id="call",
        turn_id="rendered-turn",
        text="hello",
        epoch=1,
        text_start=0,
        text_end=5,
        total_samples=40,
        planned_samples=100,
        played_samples=40,
        truncated=True,
    )
    live = AudioFragment(
        fragment_id="live",
        voice_call_id="call",
        turn_id="live-turn",
        text="hello",
        epoch=1,
        text_start=0,
        text_end=5,
        total_samples=40,
        played_samples=40,
        truncated=True,
    )
    connection._fragments = {"rendered": rendered, "live": live}

    assert connection._heard_through_for_turn("rendered-turn") == 2
    assert connection._heard_through_for_turn("live-turn") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("rendered", [False, True])
async def test_cancelled_audio_fragment_always_closes_its_frame(
    runtime,
    monkeypatch,
    rendered: bool,
) -> None:
    class Browser:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []
            self.connection: LocalVoiceConnection | None = None

        async def send_json(self, payload: dict[str, object]) -> None:
            self.events.append((str(payload["type"]), payload))

        async def send_bytes(self, payload: bytes) -> None:
            self.events.append(("pcm", payload))
            assert self.connection is not None
            self.connection.epoch += 1

    class Synthesizer:
        async def stream_pcm(self, *_args, **_kwargs):
            yield b"\x01\x00" * 20_000
            yield b"\x02\x00" * 20_000

    browser = Browser()
    connection = LocalVoiceConnection(
        runtime,
        browser,
        TextGenerationService(runtime),
    )
    browser.connection = connection
    connection.epoch = 1
    connection.voice_call_id = "call"
    monkeypatch.setattr(runtime, "speech_synthesizer", Synthesizer())
    monkeypatch.setattr(connection, "_record_audio_span", lambda _fragment: None)
    monkeypatch.setattr(
        connection, "_update_voice_call", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(connection, "_mark_first_audio", lambda: None)

    if rendered:
        await connection._send_rendered_fragment(
            "turn",
            RenderedAudioFragment(
                text="spoken",
                pcm=b"\x01\x00" * 40_000,
                text_start=0,
                text_end=6,
            ),
            epoch=1,
        )
    else:
        await connection._stream_text_fragment(
            turn_id="turn",
            text="spoken",
            text_start=0,
            delivery_plan=DeliveryPlan.neutral(),
            epoch=1,
        )

    event_types = [event_type for event_type, _payload in browser.events]
    assert event_types == ["audio.start", "pcm", "audio.done"]
    done = browser.events[-1][1]
    assert isinstance(done, dict)
    assert done["totalSamples"] > 0


def test_transcript_turn_retains_authored_delivery_provenance(runtime) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])

    current = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Current spoken turn.",
        delivery_plan=_valid_plan(),
        delivery_plan_authored=True,
    )
    historical = runtime.sessions.add_turn(
        session["id"],
        "assistant",
        "Historical or non-envelope turn.",
        delivery_plan=_valid_plan(),
    )

    turns = runtime.sessions.turns(session["id"])
    assert current["deliveryPlanAuthored"] is True
    assert turns[0]["deliveryPlanAuthored"] is True
    assert historical["deliveryPlanAuthored"] is None
    assert turns[1]["deliveryPlanAuthored"] is None


@pytest.mark.asyncio
async def test_spoken_generation_records_authored_and_fallback_delivery(
    runtime,
) -> None:
    class DeliveryCognition:
        answer = _envelope(_valid_plan(), "Authored delivery.")

        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "test",
                "authorModel": "test-delivery-author",
                "answer": self.answer,
                "turnPlan": compiled["turnPlan"],
            }

    cognition = DeliveryCognition()
    runtime.cognition = cognition
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)

    authored_job = service.create(
        session["id"],
        "Use an authored plan.",
        response_mode="spoken",
    )
    await service.run(authored_job["id"])
    cognition.answer = "Use the fallback plan."
    fallback_job = service.create(
        session["id"],
        "Omit the plan.",
        response_mode="spoken",
    )
    await service.run(fallback_job["id"])

    assistant_turns = [
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["role"] == "assistant"
    ]
    assert assistant_turns[0]["deliveryPlanAuthored"] is True
    assert assistant_turns[1]["deliveryPlanAuthored"] is False


@pytest.mark.asyncio
async def test_spoken_generation_releases_exact_prose_when_delivery_header_is_missing(
    runtime,
) -> None:
    class ConversationCognition:
        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "test",
                "authorModel": "test-envelope-author",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class RetryAuthor:
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, messages, **kwargs):
            self.calls += 1
            yield ProviderEvent(
                type="text_delta",
                data={"text": "Unwrapped but otherwise audible prose."},
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    author = RetryAuthor()
    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["glm"] = author
    runtime.conversation_agents["deepseek"] = author
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please answer out loud.",
        response_mode="spoken",
    )

    await service.run(job["id"])

    completed = service.get(job["id"])
    assistant_turns = [
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["role"] == "assistant"
    ]
    assert completed["status"] == "complete"
    assert author.calls == 1
    assert [turn["content"] for turn in assistant_turns] == [
        "Unwrapped but otherwise audible prose."
    ]
    assert completed["deliveryPlan"] == DeliveryPlan.neutral().as_dict()
    assert completed["deliveryPlanSource"] == "neutral_deadline"
    assert completed["deepseekHeaderValid"] is False
    assert assistant_turns[0]["deliveryPlanSource"] == "neutral_deadline"


@pytest.mark.asyncio
async def test_spoken_generation_deadlines_a_slow_header_without_cancelling_deepseek(
    runtime,
    monkeypatch,
) -> None:
    header_sent = asyncio.Event()
    release_tail = asyncio.Event()
    plan_json = json.dumps(_valid_plan(), separators=(",", ":"))

    class ConversationCognition:
        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class SlowHeaderAuthor:
        calls = 0

        async def stream(self, messages, **kwargs):
            self.calls += 1
            yield ProviderEvent(
                type="text_delta",
                data={"text": DELIVERY_TAG_OPEN + plan_json[:24]},
            )
            header_sent.set()
            await release_tail.wait()
            yield ProviderEvent(
                type="text_delta",
                data={
                    "text": (
                        plan_json[24:] + DELIVERY_TAG_CLOSE + "DeepSeek's exact answer."
                    )
                },
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.cognition = ConversationCognition()
    author = SlowHeaderAuthor()
    runtime.conversation_agents["glm"] = author
    runtime.conversation_agents["deepseek"] = author
    monkeypatch.setattr(
        "maya.generation.DeliveryEnvelopeParser",
        lambda: DeliveryEnvelopeParser(header_timeout_seconds=0.01),
    )
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please answer out loud.",
        response_mode="spoken",
    )

    run_task = asyncio.create_task(service.run(job["id"]))
    await asyncio.wait_for(header_sent.wait(), timeout=1)
    for _attempt in range(50):
        running = service.get(job["id"])
        if running["deepseekHeaderValid"] is False:
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail("The optional delivery-header deadline did not fire")

    assert running["status"] == "running"
    assert running["partialText"] == ""
    assert running["deliveryPlanSource"] == "neutral_deadline"

    release_tail.set()
    await asyncio.wait_for(run_task, timeout=1)

    completed = service.get(job["id"])
    assistant = next(
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["role"] == "assistant"
    )
    assert author.calls == 1
    assert completed["status"] == "complete"
    assert completed["partialText"] == "DeepSeek's exact answer."
    assert completed["deliveryPlanSource"] == "neutral_deadline"
    assert completed["deepseekHeaderValid"] is False
    assert assistant["content"] == "DeepSeek's exact answer."
    assert assistant["deliveryPlanSource"] == "neutral_deadline"


@pytest.mark.asyncio
async def test_spoken_generation_does_not_retry_provider_contract_error(
    runtime,
) -> None:
    class ConversationCognition:
        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "test",
                "authorModel": "test-contract-author",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class ContractFailingAuthor:
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, messages, **kwargs):
            self.calls += 1
            yield ProviderEvent(
                type="error",
                data={
                    "code": "output_contract_invalid_json",
                    "message": "Invalid JSON.",
                },
            )

    author = ContractFailingAuthor()
    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["glm"] = author
    runtime.conversation_agents["deepseek"] = author
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please answer out loud.",
        response_mode="spoken",
    )

    await service.run(job["id"])

    failed = service.get(job["id"])
    assert author.calls == 1
    assert failed["status"] == "error"
    assert failed["finishReason"] == "output_contract_invalid_json"
    assert failed["error"] == "Invalid JSON."


@pytest.mark.asyncio
async def test_spoken_generation_rejects_a_whitespace_only_answer(
    runtime,
) -> None:
    class ConversationCognition:
        async def route_turn(self, *, compiled, **kwargs):
            return {
                "authorProvider": "test",
                "authorModel": "test-whitespace-author",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class WhitespaceAuthor:
        async def stream(self, messages, **kwargs):
            yield ProviderEvent(type="text_delta", data={"text": " \n\t "})
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["glm"] = WhitespaceAuthor()
    runtime.conversation_agents["deepseek"] = WhitespaceAuthor()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please answer out loud.",
        response_mode="spoken",
    )

    await service.run(job["id"])

    failed = service.get(job["id"])
    assistant_turns = [
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["role"] == "assistant"
    ]
    assert failed["status"] == "error"
    assert failed["error"] == "Selected author returned no audible prose."
    assert assistant_turns == []


@pytest.mark.asyncio
async def test_spoken_generation_can_override_brain_and_supply_nonbinding_preamble(
    runtime,
) -> None:
    captured: dict = {}

    class ConversationCognition:
        async def route_turn(self, *, compiled, selected_brain, **kwargs):
            captured["selected_brain"] = selected_brain
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class StreamingAuthor:
        async def stream(self, messages, **kwargs):
            captured["messages"] = messages
            captured["output_contract"] = kwargs.get("output_contract")
            yield ProviderEvent(
                type="text_delta",
                data={
                    "text": _envelope(
                        _valid_plan(),
                        "The authoritative answer.",
                    )
                },
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["deepseek"] = StreamingAuthor()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)

    job = service.create(
        session["id"],
        "Please answer out loud.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
        nonbinding_preamble_text="I think I see where this is going.",
    )
    with runtime.database.connect() as database:
        stored_preamble = database.execute(
            """
            SELECT nonbinding_preamble_text
            FROM text_generation_jobs
            WHERE id = ?
            """,
            (job["id"],),
        ).fetchone()[0]
    assert stored_preamble is None
    assert service._nonbinding_preambles[str(job["id"])] == (
        "I think I see where this is going."
    )
    await service.run(job["id"])

    completed = service.get(job["id"])
    serialized_messages = json.dumps(captured["messages"])
    assistant = next(
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["role"] == "assistant"
    )
    assert completed["status"] == "complete"
    assert completed["conversationBrain"] == "deepseek"
    assert completed["nonbindingPreambleText"] is None
    assert str(job["id"]) not in service._nonbinding_preambles
    assert captured["selected_brain"] == "deepseek"
    assert captured["output_contract"] == "spoken_delivery_stream_v1"
    assert "NONBINDING_PENDING_GEMMA_PREAMBLE" in serialized_messages
    assert "may or may not be heard" in serialized_messages
    assert "pivot, correct, or ignore it" in serialized_messages
    assert assistant["content"] == "The authoritative answer."
    assert assistant["authorityRole"] == "authoritative_answer"
    assert assistant["deliveryPlanSource"] == "deepseek"


def test_database_initialize_scrubs_legacy_nonbinding_preamble(
    runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please keep this pending preamble ephemeral.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET nonbinding_preamble_text = ?
            WHERE id = ?
            """,
            ("Legacy unheard Gemma clause.", job["id"]),
        )

    runtime.database.initialize()

    with runtime.database.connect() as database:
        stored = database.execute(
            """
            SELECT nonbinding_preamble_text
            FROM text_generation_jobs
            WHERE id = ?
            """,
            (job["id"],),
        ).fetchone()[0]
    assert stored is None


def test_retired_committed_bridge_cannot_be_created_or_recovered(
    runtime,
) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    with pytest.raises(TypeError):
        service.create(
            session["id"],
            "The retired binding bridge must stay unreachable.",
            response_mode="spoken",
            committed_bridge_text="Legacy words that must not bind DeepSeek.",
        )

    job = service.create(
        session["id"],
        "Recover this queued job without its retired bridge.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET committed_bridge_text = ?
            WHERE id = ?
            """,
            ("Legacy words that must not bind DeepSeek.", job["id"]),
        )

    assert service.recoverable() == [job["id"]]
    with runtime.database.connect() as database:
        stored = database.execute(
            """
            SELECT committed_bridge_text
            FROM text_generation_jobs
            WHERE id = ?
            """,
            (job["id"],),
        ).fetchone()[0]
    assert stored is None


def test_database_initialize_preserves_only_terminal_bridge_history(
    runtime,
) -> None:
    service = TextGenerationService(runtime)
    active_session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    active = service.create(
        active_session["id"],
        "An unfinished legacy bridge job.",
    )
    terminal_session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    terminal = service.create(
        terminal_session["id"],
        "A historical completed bridge job.",
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET committed_bridge_text = ?
            WHERE id = ?
            """,
            ("Unfinished legacy binding.", active["id"]),
        )
        database.execute(
            """
            UPDATE text_generation_jobs
            SET committed_bridge_text = ?, status = 'complete',
                phase = 'complete'
            WHERE id = ?
            """,
            ("Historical bridge provenance.", terminal["id"]),
        )

    runtime.database.initialize()

    with runtime.database.connect() as database:
        values = {
            str(row["id"]): row["committed_bridge_text"]
            for row in database.execute(
                """
                SELECT id, committed_bridge_text
                FROM text_generation_jobs
                WHERE id IN (?, ?)
                """,
                (active["id"], terminal["id"]),
            ).fetchall()
        }
    assert values[str(active["id"])] is None
    assert values[str(terminal["id"])] == ("Historical bridge provenance.")


@pytest.mark.asyncio
async def test_spoken_generation_atomically_claims_one_deepseek_call(
    runtime,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class ConversationCognition:
        async def route_turn(self, *, compiled, **_kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class SlowAuthor:
        calls = 0

        async def stream(self, messages, **_kwargs):
            del messages
            self.calls += 1
            started.set()
            await release.wait()
            yield ProviderEvent(
                type="text_delta",
                data={"text": "One authoritative response only."},
            )
            yield ProviderEvent(
                type="complete",
                data={"finishReason": "stop"},
            )

    author = SlowAuthor()
    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["deepseek"] = author
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Please answer once.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
        acoustic_observations={"pace": 1.0},
    )

    first = asyncio.create_task(service.run(str(job["id"])))
    await asyncio.wait_for(started.wait(), timeout=1)
    second = asyncio.create_task(service.run(str(job["id"])))
    await asyncio.sleep(0.05)
    assert author.calls == 1
    assert str(job["id"]) in service._acoustic_observations
    release.set()
    await asyncio.gather(first, second)

    completed = service.get(str(job["id"]))
    assert completed["status"] == "complete"
    assert completed["attempt"] == 1
    assert author.calls == 1


@pytest.mark.asyncio
async def test_performed_user_message_is_deepseek_only_and_ephemeral(
    runtime,
) -> None:
    canonical = "I think the synthetic catalog lists that book, right?"
    performed = (
        "<heard-utterance>[quiet, rough lower register] "
        "I think the synthetic catalog lists that book, [brief pause; pitch rises] right?"
        "</heard-utterance>"
    )
    captured: dict[str, object] = {}

    class ConversationCognition:
        async def route_turn(self, *, compiled, **_kwargs):
            captured["cognition_messages"] = compiled["messages"]
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class Author:
        async def stream(self, messages, **_kwargs):
            captured["author_messages"] = messages
            yield ProviderEvent(
                type="text_delta",
                data={"text": _envelope(_valid_plan(), "I hear the distinction.")},
            )
            yield ProviderEvent(type="complete", data={"finishReason": "stop"})

    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["deepseek"] = Author()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        canonical,
        response_mode="spoken",
        conversation_brain_override="deepseek",
        provider_user_message=performed,
    )

    await service.run(str(job["id"]))

    completed = service.get(str(job["id"]))
    turns = runtime.sessions.turns(session["id"])
    snapshot = service.experiment_context_snapshot(str(job["id"]))
    assert completed["status"] == "complete"
    assert completed["conversationBrain"] == "deepseek"
    assert completed["authorProvider"] == "deepseek"
    assert completed["deliveryPlanSource"] == "deepseek"
    assert turns[0]["role"] == "user"
    assert turns[0]["content"] == canonical
    assert turns[1]["content"] == "I hear the distinction."
    assert captured["cognition_messages"][-1]["content"] == performed
    assert captured["author_messages"][-1]["content"] == performed
    assert snapshot is not None
    assert snapshot["userMessage"] == canonical
    assert snapshot["transientPerformedUtteranceRedacted"] is True
    assert performed not in json.dumps(snapshot)
    assert str(job["id"]) not in service._provider_user_messages


def test_spoken_recovery_never_replays_an_attempted_job(runtime) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Do not replay this spoken turn.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET status = 'running', phase = 'generation', attempt_no = 1
            WHERE id = ?
            """,
            (job["id"],),
        )

    assert str(job["id"]) not in service.recoverable()
    recovered = service.get(str(job["id"]))
    assert recovered["status"] == "error"
    assert recovered["finishReason"] == "spoken_retry_prohibited"


def test_spoken_recovery_keeps_an_unattempted_queued_job(runtime) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "This queued job has not called DeepSeek.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )

    assert str(job["id"]) in service.recoverable()
    recovered = service.get(str(job["id"]))
    assert recovered["status"] == "queued"
    assert recovered["attempt"] == 0


@pytest.mark.asyncio
async def test_spoken_cancel_with_duplicate_runner_stays_cancelled(
    runtime,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class ConversationCognition:
        async def route_turn(self, *, compiled, **_kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": None,
                "turnPlan": compiled["turnPlan"],
            }

    class SlowAuthor:
        calls = 0

        async def stream(self, messages, **_kwargs):
            del messages
            self.calls += 1
            started.set()
            await release.wait()
            yield ProviderEvent(
                type="text_delta",
                data={"text": "This must not revive cancellation."},
            )
            yield ProviderEvent(
                type="complete",
                data={"finishReason": "stop"},
            )

    author = SlowAuthor()
    runtime.cognition = ConversationCognition()
    runtime.conversation_agents["deepseek"] = author
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Cancel this one.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
        nonbinding_preamble_text="This pending clause must remain ephemeral.",
    )

    owner = asyncio.create_task(service.run(str(job["id"])))
    await asyncio.wait_for(started.wait(), timeout=1)
    assert str(job["id"]) in service._nonbinding_preambles
    service.cancel(str(job["id"]))
    assert str(job["id"]) not in service._nonbinding_preambles
    duplicate = asyncio.create_task(service.run(str(job["id"])))
    await duplicate
    release.set()
    await owner

    assert author.calls == 1
    assert service.get(str(job["id"]))["status"] == "cancelled"


def test_recovery_terminalizes_stale_spoken_cancellation(runtime) -> None:
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "This cancellation survived a restart.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
        nonbinding_preamble_text="This stale preamble must be discarded.",
    )
    assert str(job["id"]) in service._nonbinding_preambles
    with runtime.database.transaction() as database:
        database.execute(
            """
            UPDATE text_generation_jobs
            SET status = 'cancel_requested', phase = 'cancelling',
                attempt_no = 1
            WHERE id = ?
            """,
            (job["id"],),
        )

    assert str(job["id"]) not in service.recoverable()
    assert service.get(str(job["id"]))["status"] == "cancelled"
    assert str(job["id"]) not in service._nonbinding_preambles


@pytest.mark.asyncio
async def test_late_cancel_wins_and_preserves_acknowledged_prefix(
    runtime,
    monkeypatch,
) -> None:
    class ConversationCognition:
        async def route_turn(self, *, compiled, **_kwargs):
            return {
                "authorProvider": "deepseek",
                "authorModel": "deepseek-test",
                "answer": "A complete authoritative answer.",
                "turnPlan": compiled["turnPlan"],
            }

    runtime.cognition = ConversationCognition()
    session = runtime.sessions.start(runtime.identity.active()["contentHash"])
    service = TextGenerationService(runtime)
    job = service.create(
        session["id"],
        "Race the terminal update.",
        response_mode="spoken",
        conversation_brain_override="deepseek",
    )
    original_finish = service._finish

    def cancel_at_finish(job_id, **kwargs):
        if kwargs["status"] == "complete":
            assistant_turn_id = kwargs["assistant_turn_id"]
            assert assistant_turn_id is not None
            runtime.sessions.update_delivery(
                assistant_turn_id,
                delivery_state="pending",
                heard_through=5,
            )
            service.cancel(job_id)
        return original_finish(job_id, **kwargs)

    monkeypatch.setattr(service, "_finish", cancel_at_finish)
    await service.run(str(job["id"]))

    cancelled = service.get(str(job["id"]))
    assistant = next(
        turn
        for turn in runtime.sessions.turns(session["id"])
        if turn["id"] == cancelled["assistantTurnId"]
    )
    assert cancelled["status"] == "cancelled"
    assert assistant["deliveryState"] == "interrupted"
    assert assistant["heardThrough"] == 5
