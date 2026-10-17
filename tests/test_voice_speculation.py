from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from maya.contracts import ProviderEvent
from maya.voice_speculation import (
    PCMByteReplay,
    PCMReplayCapacityError,
    ProviderEventReplay,
)


def _event(event_type: str, **data) -> ProviderEvent:
    return ProviderEvent(type=event_type, data=data)


@pytest.mark.asyncio
async def test_late_consumer_replays_buffer_then_follows_live_tail() -> None:
    first_buffered = asyncio.Event()
    release_tail = asyncio.Event()
    now = [10.0]
    first = _event("reasoning_delta", text="hidden reasoning")
    second = _event("text_delta", text="First audible text.")
    terminal = _event("complete", finishReason="stop")

    async def source() -> AsyncIterator[ProviderEvent]:
        yield first
        first_buffered.set()
        await release_tail.wait()
        now[0] = 10.125
        yield second
        yield terminal

    replay = ProviderEventReplay(source(), clock=lambda: now[0])
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)

    consumer = replay.events()
    assert await anext(consumer) is first
    live_tail = asyncio.create_task(anext(consumer))
    await asyncio.sleep(0)
    assert live_tail.done() is False

    release_tail.set()
    assert await asyncio.wait_for(live_tail, timeout=1) is second
    assert await anext(consumer) is terminal
    with pytest.raises(StopAsyncIteration):
        await anext(consumer)
    await producer

    assert replay.terminal is True
    assert replay.completed is True
    assert replay.cancelled is False
    assert replay.error is None
    assert replay.first_text_at == 10.125
    assert replay.first_text_elapsed_ms == 125


@pytest.mark.asyncio
async def test_consumer_can_start_after_producer_has_fully_completed() -> None:
    events = [
        _event("text_delta", text="Already buffered."),
        _event("complete", finishReason="stop"),
    ]

    async def source() -> AsyncIterator[ProviderEvent]:
        for event in events:
            yield event

    replay = ProviderEventReplay(source())
    await replay.start()

    assert [event async for event in replay.events()] == events
    assert replay.terminal is True
    assert replay.completed is True
    assert replay.buffered_event_count == 2


@pytest.mark.asyncio
async def test_replay_allows_only_one_producer_and_one_consumer() -> None:
    release = asyncio.Event()

    async def source() -> AsyncIterator[ProviderEvent]:
        await release.wait()
        yield _event("complete", finishReason="stop")

    replay = ProviderEventReplay(source())
    producer = replay.start()
    first_consumer = replay.events()

    with pytest.raises(RuntimeError, match="producer already started"):
        replay.start()
    with pytest.raises(RuntimeError, match="consumer already claimed"):
        replay.events()

    replay.cancel()
    with pytest.raises(asyncio.CancelledError):
        await producer
    assert [event async for event in first_consumer] == []


@pytest.mark.asyncio
async def test_producer_exception_is_exposed_after_buffered_events() -> None:
    first = _event("text_delta", text="Retain this prefix.")
    failure = RuntimeError("provider stream failed")

    async def source() -> AsyncIterator[ProviderEvent]:
        yield first
        raise failure

    replay = ProviderEventReplay(source())
    await replay.start()
    consumer = replay.events()

    assert await anext(consumer) is first
    with pytest.raises(RuntimeError, match="provider stream failed") as raised:
        await anext(consumer)

    assert raised.value is failure
    assert replay.terminal is True
    assert replay.completed is False
    assert replay.cancelled is False
    assert replay.error is failure


@pytest.mark.asyncio
async def test_cancel_wakes_consumer_and_can_retain_buffered_prefix() -> None:
    first_buffered = asyncio.Event()
    producer_cancelled = asyncio.Event()
    first = _event("text_delta", text="Buffered before cancellation.")

    async def source() -> AsyncIterator[ProviderEvent]:
        try:
            yield first
            first_buffered.set()
            await asyncio.Event().wait()
        finally:
            producer_cancelled.set()

    replay = ProviderEventReplay(source())
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    consumer = replay.events()
    assert await anext(consumer) is first
    waiting = asyncio.create_task(anext(consumer))
    await asyncio.sleep(0)

    assert replay.cancel(wipe_buffer=False) is True
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await producer
    await asyncio.wait_for(producer_cancelled.wait(), timeout=1)

    assert replay.terminal is True
    assert replay.completed is False
    assert replay.cancelled is True
    assert replay.error is None
    assert replay.buffered_event_count == 1


@pytest.mark.asyncio
async def test_cancel_can_wipe_buffer_before_consumer_claims_it() -> None:
    first_buffered = asyncio.Event()

    async def source() -> AsyncIterator[ProviderEvent]:
        yield _event("text_delta", text="Ephemeral candidate.")
        first_buffered.set()
        await asyncio.Event().wait()

    replay = ProviderEventReplay(source())
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)

    assert replay.buffered_event_count == 1
    assert replay.cancel(wipe_buffer=True) is True
    assert replay.buffered_event_count == 0
    assert [event async for event in replay.events()] == []
    with pytest.raises(asyncio.CancelledError):
        await producer


@pytest.mark.asyncio
async def test_late_producer_completion_cannot_append_or_resurrect_cancelled_state() -> None:
    first_buffered = asyncio.Event()
    cancellation_swallowed = asyncio.Event()
    late = _event("text_delta", text="This late event must never appear.")

    async def cancellation_resistant_source() -> AsyncIterator[ProviderEvent]:
        yield _event("text_delta", text="Initial candidate.")
        first_buffered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_swallowed.set()
        yield late

    replay = ProviderEventReplay(cancellation_resistant_source())
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)

    assert replay.cancel(wipe_buffer=True) is True
    await asyncio.wait_for(cancellation_swallowed.wait(), timeout=1)
    await asyncio.wait_for(producer, timeout=1)

    assert replay.terminal is True
    assert replay.completed is False
    assert replay.cancelled is True
    assert replay.error is None
    assert replay.buffered_event_count == 0
    assert [event async for event in replay.events()] == []


@pytest.mark.asyncio
async def test_provider_error_event_is_replayed_without_content_interpretation() -> None:
    provider_error = _event(
        "error",
        code="provider_error",
        message="Provider reported an error event.",
    )

    async def source() -> AsyncIterator[ProviderEvent]:
        yield provider_error

    replay = ProviderEventReplay(source())
    await replay.start()

    assert [event async for event in replay.events()] == [provider_error]
    assert replay.completed is True
    assert replay.error is None


@pytest.mark.asyncio
async def test_terminal_replay_can_be_wiped_without_rewriting_outcome() -> None:
    async def source() -> AsyncIterator[ProviderEvent]:
        yield _event("text_delta", text="Completed candidate.")

    replay = ProviderEventReplay(source())
    await replay.start()
    assert replay.completed is True
    assert replay.buffered_event_count == 1

    assert replay.cancel(wipe_buffer=True) is False
    assert replay.completed is True
    assert replay.cancelled is False
    assert replay.buffered_event_count == 0


@pytest.mark.asyncio
async def test_pcm_late_consumer_replays_prefix_then_live_tail_and_wipes_owned_chunks(
) -> None:
    first_buffered = asyncio.Event()
    release_tail = asyncio.Event()
    now = [20.0]

    async def source() -> AsyncIterator[bytes]:
        now[0] = 20.05
        yield b"\x01\x02"
        first_buffered.set()
        await release_tail.wait()
        now[0] = 20.125
        yield b"\x03\x04"
        now[0] = 20.2

    replay = PCMByteReplay(
        source(),
        max_buffer_bytes=8,
        clock=lambda: now[0],
    )
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    first_owned = replay._buffers[0]

    consumer = replay.chunks()
    assert await anext(consumer) == b"\x01\x02"
    assert replay.buffered_byte_count == 2
    live_tail = asyncio.create_task(anext(consumer))
    await asyncio.sleep(0)
    assert first_owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert live_tail.done() is False

    release_tail.set()
    assert await asyncio.wait_for(live_tail, timeout=1) == b"\x03\x04"
    with pytest.raises(StopAsyncIteration):
        await anext(consumer)
    await producer

    assert replay.buffered_byte_count == 0
    assert replay.terminal is True
    assert replay.completed is True
    assert replay.cancelled is False
    assert replay.error is None
    assert replay.started_at == 20.0
    assert replay.first_chunk_at == 20.05
    assert replay.first_chunk_elapsed_ms == 50
    assert replay.terminal_at == 20.2
    assert replay.terminal_elapsed_ms == 200


@pytest.mark.asyncio
async def test_pcm_empty_chunks_are_ignored_and_exact_capacity_is_allowed() -> None:
    now = [30.0]

    async def source() -> AsyncIterator[bytes]:
        yield b""
        now[0] = 30.01
        yield b"1234"
        now[0] = 30.02

    replay = PCMByteReplay(
        source(),
        max_buffer_bytes=4,
        clock=lambda: now[0],
    )
    await replay.start()

    assert replay.buffered_byte_count == 4
    assert replay.first_chunk_elapsed_ms == 10
    assert [chunk async for chunk in replay.chunks()] == [b"1234"]
    assert replay.buffered_byte_count == 0
    assert replay.completed is True


@pytest.mark.asyncio
async def test_pcm_capacity_overflow_uses_dedicated_error_and_wipes_all_buffers(
) -> None:
    first_buffered = asyncio.Event()
    release_overflow = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        yield b"1234"
        first_buffered.set()
        await release_overflow.wait()
        yield b"5"

    replay = PCMByteReplay(source(), max_buffer_bytes=4)
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    first_owned = replay._buffers[0]

    release_overflow.set()
    await asyncio.wait_for(producer, timeout=1)

    assert first_owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert replay.terminal is True
    assert replay.completed is False
    assert replay.cancelled is False
    assert isinstance(replay.error, PCMReplayCapacityError)
    assert replay.error.max_buffer_bytes == 4
    assert replay.error.buffered_bytes == 4
    assert replay.error.incoming_bytes == 1
    with pytest.raises(PCMReplayCapacityError):
        await anext(replay.chunks())


@pytest.mark.asyncio
async def test_pcm_producer_error_wipes_retained_audio_before_consumer_error(
) -> None:
    first_buffered = asyncio.Event()
    release_error = asyncio.Event()
    failure = RuntimeError("Qwen stream failed")

    async def source() -> AsyncIterator[bytes]:
        yield b"\x10\x20"
        first_buffered.set()
        await release_error.wait()
        raise failure

    replay = PCMByteReplay(source(), max_buffer_bytes=8)
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    owned = replay._buffers[0]

    release_error.set()
    await asyncio.wait_for(producer, timeout=1)

    assert owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert replay.error is failure
    with pytest.raises(RuntimeError, match="Qwen stream failed"):
        await anext(replay.chunks())


@pytest.mark.asyncio
async def test_pcm_cancel_wipes_retained_audio_and_wakes_waiting_consumer() -> None:
    source_started = asyncio.Event()
    release_source = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        source_started.set()
        await release_source.wait()
        yield b"late"

    replay = PCMByteReplay(source(), max_buffer_bytes=8)
    producer = replay.start()
    await asyncio.wait_for(source_started.wait(), timeout=1)
    consumer = replay.chunks()
    waiting = asyncio.create_task(anext(consumer))
    await asyncio.sleep(0)

    assert replay.cancel() is True
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await producer
    assert replay.buffered_byte_count == 0
    assert replay.cancelled is True
    assert replay.completed is False


@pytest.mark.asyncio
async def test_pcm_cancel_wipes_chunk_currently_held_by_consumer() -> None:
    first_buffered = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        yield b"\x01\x02\x03\x04"
        first_buffered.set()
        await asyncio.Event().wait()

    replay = PCMByteReplay(source(), max_buffer_bytes=8)
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    owned = replay._buffers[0]
    consumer = replay.chunks()

    assert await anext(consumer) == b"\x01\x02\x03\x04"
    assert replay._in_flight is owned
    assert replay.cancel() is True
    assert owned == bytearray()
    assert replay.buffered_byte_count == 0
    with pytest.raises(StopAsyncIteration):
        await anext(consumer)
    with pytest.raises(asyncio.CancelledError):
        await producer


@pytest.mark.asyncio
async def test_pcm_consumer_close_zeroes_chunk_after_early_exit() -> None:
    async def source() -> AsyncIterator[bytes]:
        yield b"\x05\x06"

    replay = PCMByteReplay(source(), max_buffer_bytes=8)
    await replay.start()
    owned = replay._buffers[0]
    consumer = replay.chunks()

    assert await anext(consumer) == b"\x05\x06"
    await consumer.aclose()

    assert owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert replay.completed is True


@pytest.mark.asyncio
async def test_pcm_late_producer_cannot_append_or_resurrect_after_cancel() -> None:
    first_buffered = asyncio.Event()
    cancellation_swallowed = asyncio.Event()

    async def cancellation_resistant_source() -> AsyncIterator[bytes]:
        yield b"first"
        first_buffered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_swallowed.set()
        yield b"late"

    replay = PCMByteReplay(
        cancellation_resistant_source(),
        max_buffer_bytes=16,
    )
    producer = replay.start()
    await asyncio.wait_for(first_buffered.wait(), timeout=1)
    first_owned = replay._buffers[0]

    assert replay.cancel() is True
    await asyncio.wait_for(cancellation_swallowed.wait(), timeout=1)
    await asyncio.wait_for(producer, timeout=1)

    assert first_owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert replay.terminal is True
    assert replay.cancelled is True
    assert replay.completed is False
    assert replay.error is None
    assert [chunk async for chunk in replay.chunks()] == []


@pytest.mark.asyncio
async def test_pcm_replay_allows_only_one_producer_and_one_consumer() -> None:
    async def source() -> AsyncIterator[bytes]:
        yield b"one"

    replay = PCMByteReplay(source(), max_buffer_bytes=8)
    producer = replay.start()
    consumer = replay.chunks()

    with pytest.raises(RuntimeError, match="producer already started"):
        replay.start()
    with pytest.raises(RuntimeError, match="consumer already claimed"):
        replay.chunks()

    await producer
    assert [chunk async for chunk in consumer] == [b"one"]


@pytest.mark.asyncio
async def test_pcm_terminal_cancel_wipes_without_rewriting_completed_state() -> None:
    async def source() -> AsyncIterator[bytes]:
        yield b"completed"

    replay = PCMByteReplay(source(), max_buffer_bytes=16)
    await replay.start()
    owned = replay._buffers[0]

    assert replay.cancel() is False
    assert owned == bytearray()
    assert replay.buffered_byte_count == 0
    assert replay.completed is True
    assert replay.cancelled is False


def test_pcm_replay_requires_a_positive_capacity() -> None:
    async def source() -> AsyncIterator[bytes]:
        yield b"unused"

    with pytest.raises(ValueError, match="positive integer"):
        PCMByteReplay(source(), max_buffer_bytes=0)
    with pytest.raises(ValueError, match="positive integer"):
        PCMByteReplay(source(), max_buffer_bytes=True)
    with pytest.raises(ValueError, match="positive integer"):
        PCMByteReplay(source(), max_buffer_bytes=4.5)
