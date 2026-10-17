from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from voice_sidecar.app import (
    _ListenAudioBackpressureError,
    _ListenAudioPump,
    _run_listen_session,
)


class _BlockedInputSession:
    def __init__(self) -> None:
        self.events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.feed_started = asyncio.Event()
        self.feed_cancelled = asyncio.Event()
        self.control_handled = asyncio.Event()
        self.release_feed = asyncio.Event()
        self.started = False
        self.closed = False
        self.closed_after_feed_cancel = False
        self.control_errors: list[str] = []

    def start(self) -> None:
        self.started = True

    async def feed(self, _pcm: bytes) -> None:
        self.feed_started.set()
        try:
            await self.release_feed.wait()
        except asyncio.CancelledError:
            self.feed_cancelled.set()
            raise

    async def handle_control(self, payload: Any) -> None:
        assert self.feed_started.is_set()
        assert not self.release_feed.is_set()
        assert payload == {"type": "gemma.request"}
        self.control_handled.set()

    def report_control_error(self, message: str) -> None:
        self.control_errors.append(message)

    async def close(self) -> None:
        self.closed_after_feed_cancel = self.feed_cancelled.is_set()
        self.closed = True


class _InputRuntime:
    def __init__(self, session: _BlockedInputSession) -> None:
        self.session = session

    def open_session(self, *_args, **_kwargs) -> _BlockedInputSession:
        return self.session


class _ListenWebSocket:
    def __init__(self, session: _BlockedInputSession) -> None:
        self.session = session
        self.index = 0
        self.sent: list[dict[str, Any]] = []
        self.close_code: int | None = None

    async def receive(self) -> dict[str, Any]:
        self.index += 1
        if self.index == 1:
            return {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "type": "session.config",
                        "audio": {
                            "format": "pcm_s16le",
                            "sample_rate": 16_000,
                            "channels": 1,
                        },
                    }
                ),
            }
        if self.index == 2:
            return {
                "type": "websocket.receive",
                "bytes": b"\x01\x00" * 320,
            }
        if self.index == 3:
            await self.session.feed_started.wait()
            return {
                "type": "websocket.receive",
                "text": json.dumps({"type": "gemma.request"}),
            }
        await self.session.control_handled.wait()
        return {"type": "websocket.disconnect"}

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def close(self, *, code: int) -> None:
        self.close_code = code


@pytest.mark.asyncio
async def test_listen_control_overtakes_blocked_pcm_processing() -> None:
    session = _BlockedInputSession()
    websocket = _ListenWebSocket(session)

    await asyncio.wait_for(
        _run_listen_session(
            websocket,  # type: ignore[arg-type]
            _InputRuntime(session),  # type: ignore[arg-type]
        ),
        timeout=1,
    )

    assert session.started is True
    assert session.control_handled.is_set()
    assert session.feed_cancelled.is_set()
    assert session.closed is True
    assert session.closed_after_feed_cancel is True
    assert session.control_errors == []
    assert websocket.close_code is None


@pytest.mark.asyncio
async def test_listen_audio_pump_is_fifo_single_consumer_and_bounded() -> None:
    class RecordingSession:
        def __init__(self) -> None:
            self.frames: list[bytes] = []
            self.concurrent = 0
            self.max_concurrent = 0
            self.complete = asyncio.Event()

        async def feed(self, pcm: bytes) -> None:
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
            await asyncio.sleep(0)
            self.frames.append(bytes(pcm))
            self.concurrent -= 1
            if len(self.frames) == 3:
                self.complete.set()

    session = RecordingSession()
    pump = _ListenAudioPump(session, max_pending_bytes=6)
    pump.submit(b"aa")
    pump.submit(b"bb")
    pump.submit(b"cc")
    with pytest.raises(_ListenAudioBackpressureError):
        pump.submit(b"d")

    worker = asyncio.create_task(pump.run())
    await asyncio.wait_for(session.complete.wait(), timeout=1)
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)
    pump.clear()

    assert session.frames == [b"aa", b"bb", b"cc"]
    assert session.max_concurrent == 1
    assert pump.pending_bytes == 0
