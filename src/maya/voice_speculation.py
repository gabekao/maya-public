from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Callable

from maya.contracts import ProviderEvent


class PCMReplayCapacityError(RuntimeError):
    """The owned hidden-PCM buffer could not accept another chunk."""

    def __init__(
        self,
        *,
        max_buffer_bytes: int,
        buffered_bytes: int,
        incoming_bytes: int,
    ) -> None:
        self.max_buffer_bytes = max_buffer_bytes
        self.buffered_bytes = buffered_bytes
        self.incoming_bytes = incoming_bytes
        super().__init__(
            "PCM replay buffer capacity exceeded "
            f"({buffered_bytes} retained + {incoming_bytes} incoming > "
            f"{max_buffer_bytes} bytes)"
        )


class ProviderEventReplay:
    """Buffer one provider stream for one later replaying consumer.

    The replay is entirely process-local. Provider events are retained by
    reference until the owner requests a wipe. A consumer that starts late
    receives the existing prefix in order and then waits for the producer's
    live tail.

    Lifecycle state is absorbing: once terminal, later producer activity
    cannot append events or change completion, cancellation, or error state.
    """

    def __init__(
        self,
        source: AsyncIterator[ProviderEvent],
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._source: AsyncIterator[ProviderEvent] | None = source
        self._clock = clock
        self._buffer: list[ProviderEvent] = []
        self._changed = asyncio.Event()
        self._producer_task: asyncio.Task[None] | None = None
        self._started = False
        self._consumer_claimed = False
        self._terminal = False
        self._completed = False
        self._cancelled = False
        self._error: Exception | None = None
        self._started_at: float | None = None
        self._first_text_at: float | None = None
        self._terminal_at: float | None = None

    @property
    def terminal(self) -> bool:
        return self._terminal

    @property
    def completed(self) -> bool:
        """Whether the source iterator was drained without cancellation/error."""

        return self._completed

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def error(self) -> Exception | None:
        """The exception raised by the producer iterator, if any."""

        return self._error

    @property
    def started_at(self) -> float | None:
        return self._started_at

    @property
    def terminal_at(self) -> float | None:
        return self._terminal_at

    @property
    def first_text_at(self) -> float | None:
        return self._first_text_at

    @property
    def first_text_elapsed_ms(self) -> int | None:
        if self._started_at is None or self._first_text_at is None:
            return None
        return max(
            0,
            round((self._first_text_at - self._started_at) * 1_000),
        )

    @property
    def buffered_event_count(self) -> int:
        return len(self._buffer)

    def start(self) -> asyncio.Task[None]:
        """Start the sole producer task and return it for optional observation."""

        if self._started:
            raise RuntimeError("Provider event replay producer already started")
        if self._terminal:
            raise RuntimeError("Provider event replay is already terminal")
        self._started = True
        self._started_at = self._clock()
        task = asyncio.create_task(
            self._produce(),
            name="provider-event-replay",
        )
        self._producer_task = task
        return task

    def events(self) -> AsyncIterator[ProviderEvent]:
        """Claim and return the only replaying consumer."""

        if not self._started:
            raise RuntimeError("Provider event replay producer has not started")
        if self._consumer_claimed:
            raise RuntimeError("Provider event replay consumer already claimed")
        self._consumer_claimed = True
        return self._iterate()

    def cancel(self, *, wipe_buffer: bool = True) -> bool:
        """Terminalize the replay, cancel its producer, and wake its consumer.

        Returns ``True`` only when this call changed lifecycle state. A wipe is
        still honored after normal completion or error without rewriting that
        already-terminal outcome.
        """

        if self._terminal:
            if wipe_buffer:
                self._buffer.clear()
                self._changed.set()
            return False
        self._terminal = True
        self._cancelled = True
        self._terminal_at = self._clock()
        self._source = None
        if wipe_buffer:
            self._buffer.clear()
        task = self._producer_task
        if task is not None and not task.done():
            task.cancel()
        self._changed.set()
        return True

    async def wait_closed(self) -> None:
        """Wait until the producer has exited after completion or cancellation."""

        task = self._producer_task
        if (
            task is None
            or task is asyncio.current_task()
            or task.done()
        ):
            if task is not None and task.done():
                await asyncio.gather(task, return_exceptions=True)
            return
        await asyncio.gather(task, return_exceptions=True)

    async def aclose(self, *, wipe_buffer: bool = True) -> None:
        self.cancel(wipe_buffer=wipe_buffer)
        await self.wait_closed()

    async def _produce(self) -> None:
        source = self._source
        if source is None:
            return
        try:
            async for event in source:
                if self._terminal:
                    return
                self._buffer.append(event)
                if (
                    self._first_text_at is None
                    and event.type == "text_delta"
                    and isinstance(event.data.get("text"), str)
                    and event.data["text"] != ""
                ):
                    self._first_text_at = self._clock()
                self._changed.set()
        except asyncio.CancelledError:
            if not self._terminal:
                self._terminal = True
                self._cancelled = True
                self._terminal_at = self._clock()
                self._changed.set()
            raise
        except Exception as error:
            if not self._terminal:
                self._terminal = True
                self._error = error
                self._terminal_at = self._clock()
                self._changed.set()
        else:
            if not self._terminal:
                self._terminal = True
                self._completed = True
                self._terminal_at = self._clock()
                self._changed.set()
        finally:
            self._source = None

    async def _iterate(self) -> AsyncIterator[ProviderEvent]:
        offset = 0
        while True:
            while offset < len(self._buffer):
                event = self._buffer[offset]
                offset += 1
                yield event
            if self._terminal:
                if self._error is not None:
                    raise self._error
                return
            self._changed.clear()
            if offset < len(self._buffer) or self._terminal:
                continue
            await self._changed.wait()


class PCMByteReplay:
    """Own and replay one bounded stream of ephemeral PCM byte chunks.

    Every nonempty source chunk is copied into an owned ``bytearray``. The sole
    consumer receives immutable byte copies in order, first from the retained
    prefix and then from the live tail. Each owned buffer is zeroed and removed
    when the consumer advances or closes.

    Cancellation, producer error, and capacity overflow wipe every buffer still
    owned by the replay. Lifecycle state is absorbing, so a late producer cannot
    append PCM or change an established terminal outcome.
    """

    def __init__(
        self,
        source: AsyncIterator[bytes],
        *,
        max_buffer_bytes: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if (
            isinstance(max_buffer_bytes, bool)
            or not isinstance(max_buffer_bytes, int)
            or max_buffer_bytes <= 0
        ):
            raise ValueError("max_buffer_bytes must be a positive integer")
        self._source: AsyncIterator[bytes] | None = source
        self._max_buffer_bytes = int(max_buffer_bytes)
        self._clock = clock
        self._buffers: deque[bytearray] = deque()
        self._in_flight: bytearray | None = None
        self._buffered_bytes = 0
        self._changed = asyncio.Event()
        self._producer_task: asyncio.Task[None] | None = None
        self._started = False
        self._consumer_claimed = False
        self._terminal = False
        self._completed = False
        self._cancelled = False
        self._error: Exception | None = None
        self._started_at: float | None = None
        self._first_chunk_at: float | None = None
        self._terminal_at: float | None = None

    @property
    def terminal(self) -> bool:
        return self._terminal

    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def error(self) -> Exception | None:
        return self._error

    @property
    def started_at(self) -> float | None:
        return self._started_at

    @property
    def first_chunk_at(self) -> float | None:
        return self._first_chunk_at

    @property
    def terminal_at(self) -> float | None:
        return self._terminal_at

    @property
    def first_chunk_elapsed_ms(self) -> int | None:
        if self._started_at is None or self._first_chunk_at is None:
            return None
        return max(
            0,
            round((self._first_chunk_at - self._started_at) * 1_000),
        )

    @property
    def terminal_elapsed_ms(self) -> int | None:
        if self._started_at is None or self._terminal_at is None:
            return None
        return max(
            0,
            round((self._terminal_at - self._started_at) * 1_000),
        )

    @property
    def buffered_byte_count(self) -> int:
        """Bytes still owned, including a chunk currently yielded."""

        return self._buffered_bytes

    def start(self) -> asyncio.Task[None]:
        if self._started:
            raise RuntimeError("PCM byte replay producer already started")
        if self._terminal:
            raise RuntimeError("PCM byte replay is already terminal")
        self._started = True
        self._started_at = self._clock()
        task = asyncio.create_task(
            self._produce(),
            name="pcm-byte-replay",
        )
        self._producer_task = task
        return task

    def chunks(self) -> AsyncIterator[bytes]:
        if not self._started:
            raise RuntimeError("PCM byte replay producer has not started")
        if self._consumer_claimed:
            raise RuntimeError("PCM byte replay consumer already claimed")
        self._consumer_claimed = True
        return self._iterate()

    def cancel(self) -> bool:
        """Cancel production, wipe every owned chunk, and wake the consumer."""

        if self._terminal:
            self._wipe_all()
            self._changed.set()
            return False
        self._terminal = True
        self._cancelled = True
        self._terminal_at = self._clock()
        self._source = None
        self._wipe_all()
        task = self._producer_task
        if task is not None and not task.done():
            task.cancel()
        self._changed.set()
        return True

    async def wait_closed(self) -> None:
        """Wait until the PCM producer has exited and released its source."""

        task = self._producer_task
        if (
            task is None
            or task is asyncio.current_task()
            or task.done()
        ):
            if task is not None and task.done():
                await asyncio.gather(task, return_exceptions=True)
            return
        await asyncio.gather(task, return_exceptions=True)

    async def aclose(self) -> None:
        self.cancel()
        await self.wait_closed()

    async def _produce(self) -> None:
        source = self._source
        if source is None:
            return
        try:
            async for chunk in source:
                if self._terminal:
                    return
                if not chunk:
                    continue
                if self._first_chunk_at is None:
                    self._first_chunk_at = self._clock()
                owned = bytearray(chunk)
                incoming_bytes = len(owned)
                if (
                    incoming_bytes
                    > self._max_buffer_bytes - self._buffered_bytes
                ):
                    error = PCMReplayCapacityError(
                        max_buffer_bytes=self._max_buffer_bytes,
                        buffered_bytes=self._buffered_bytes,
                        incoming_bytes=incoming_bytes,
                    )
                    _wipe_bytearray(owned)
                    self._terminalize_error(error)
                    return
                self._buffers.append(owned)
                self._buffered_bytes += incoming_bytes
                self._changed.set()
        except asyncio.CancelledError:
            if not self._terminal:
                self._terminal = True
                self._cancelled = True
                self._terminal_at = self._clock()
                self._wipe_all()
                self._changed.set()
            raise
        except Exception as error:
            self._terminalize_error(error)
        else:
            if not self._terminal:
                self._terminal = True
                self._completed = True
                self._terminal_at = self._clock()
                self._changed.set()
        finally:
            self._source = None

    async def _iterate(self) -> AsyncIterator[bytes]:
        while True:
            while self._buffers:
                owned = self._buffers.popleft()
                self._in_flight = owned
                try:
                    yield bytes(owned)
                finally:
                    self._release_in_flight(owned)
            if self._terminal:
                if self._error is not None:
                    raise self._error
                return
            self._changed.clear()
            if self._buffers or self._terminal:
                continue
            await self._changed.wait()

    def _terminalize_error(self, error: Exception) -> None:
        if self._terminal:
            return
        self._terminal = True
        self._error = error
        self._terminal_at = self._clock()
        self._wipe_all()
        self._changed.set()

    def _release_in_flight(self, owned: bytearray) -> None:
        if self._in_flight is not owned:
            return
        retained_bytes = len(owned)
        _wipe_bytearray(owned)
        self._in_flight = None
        self._buffered_bytes = max(
            0,
            self._buffered_bytes - retained_bytes,
        )

    def _wipe_all(self) -> None:
        if self._in_flight is not None:
            _wipe_bytearray(self._in_flight)
            self._in_flight = None
        while self._buffers:
            _wipe_bytearray(self._buffers.popleft())
        self._buffered_bytes = 0


def _wipe_bytearray(value: bytearray) -> None:
    if not value:
        return
    zeroes = b"\x00" * min(64 * 1024, len(value))
    for offset in range(0, len(value), len(zeroes)):
        width = min(len(zeroes), len(value) - offset)
        value[offset : offset + width] = zeroes[:width]
    value.clear()
