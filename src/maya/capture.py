from __future__ import annotations

import json
import os
import re
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maya.util import new_id, utc_now

_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_segment(value: str, *, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT.sub("_", value).strip("._")
    return cleaned[:180] or fallback


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    with suppress(OSError):
        os.chmod(path, 0o600)


@dataclass(slots=True)
class ProviderCapture:
    recorder: FlightRecorder
    directory: Path
    capture_id: str
    session_id: str
    operation_id: str
    provider: str
    model: str
    purpose: str
    started_monotonic: float
    sequence: int = 0
    finished: bool = False
    content_chunks: list[str] = field(default_factory=list)
    reasoning_chunks: list[str] = field(default_factory=list)

    def record_http_status(self, status: int) -> None:
        self.recorder._append_jsonl(
            self.directory / "transport.jsonl",
            self._timed_record("http_status", {"status": status}),
        )

    def record_sse_line(self, line: str) -> None:
        self.sequence += 1
        self.recorder._append_jsonl(
            self.directory / "response.sse.jsonl",
            {
                **self._timed_record("sse_line", {}),
                "sequence": self.sequence,
                "line": line,
            },
        )

    def record_content(self, text: str) -> None:
        self.content_chunks.append(text)

    def record_reasoning(self, text: str) -> None:
        self.reasoning_chunks.append(text)

    def finish(
        self,
        *,
        outcome: str,
        finish_reason: str | None = None,
        validation: dict[str, Any] | None = None,
        error: str | None = None,
        response_body: str | None = None,
    ) -> None:
        if self.finished:
            return
        self.finished = True
        raw_content = "".join(self.content_chunks)
        raw_reasoning = "".join(self.reasoning_chunks)
        result = {
            "captureId": self.capture_id,
            "sessionId": self.session_id,
            "operationId": self.operation_id,
            "provider": self.provider,
            "model": self.model,
            "purpose": self.purpose,
            "outcome": outcome,
            "finishReason": finish_reason,
            "validation": validation,
            "error": error,
            "rawContent": raw_content,
            "rawContentCharacters": len(raw_content),
            "rawContentEmpty": raw_content == "",
            "rawContentWhitespaceOnly": bool(raw_content) and not raw_content.strip(),
            "rawReasoning": raw_reasoning,
            "rawReasoningCharacters": len(raw_reasoning),
            "responseBody": response_body,
            "completedAt": utc_now(),
            "elapsedMs": round((time.perf_counter() - self.started_monotonic) * 1000),
        }
        self.recorder._write_json(self.directory / "result.json", result)

    def _timed_record(self, kind: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "kind": kind,
            "capturedAt": utc_now(),
            "offsetMs": round((time.perf_counter() - self.started_monotonic) * 1000),
            **data,
        }


class FlightRecorder:
    """Explicit boot-scoped capture of sensitive local debugging artifacts."""

    def __init__(self, root: Path, *, enabled: bool):
        self.enabled = enabled
        self.root = root.resolve()
        self.boot_id = new_id("capture-boot")
        self.started_at = utc_now()
        self.started_monotonic = time.perf_counter()
        self._lock = threading.RLock()
        self.boot_directory = self.root / self.boot_id
        if not self.enabled:
            return
        self.boot_directory.mkdir(parents=True, exist_ok=False)
        with suppress(OSError):
            os.chmod(self.boot_directory, 0o700)
        self._write_json(
            self.boot_directory / "manifest.json",
            {
                "version": 1,
                "bootId": self.boot_id,
                "startedAt": self.started_at,
                "retention": "manual_deletion_only",
                "containsSensitiveContent": True,
                "captures": [
                    "deepseek_request_bodies_without_http_headers",
                    "deepseek_sse_lines",
                    "assembled_provider_content_and_reasoning",
                    "local_voice_input_text_events_without_pcm",
                    "browser_path_json_events_without_audio_bytes",
                ],
                "excluded": [
                    "authorization_headers",
                    "api_keys",
                    "microphone_pcm",
                    "synthesized_audio",
                    "canonical_memory",
                    "dataset_exports",
                ],
            },
        )

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "bootId": self.boot_id if self.enabled else None,
            "root": str(self.root) if self.enabled else None,
            "retention": "manual_deletion_only" if self.enabled else None,
        }

    def begin_provider_request(
        self,
        *,
        session_id: str | None,
        operation_id: str | None,
        provider: str,
        model: str,
        purpose: str | None,
        request: dict[str, Any],
    ) -> ProviderCapture | None:
        if not self.enabled or not session_id:
            return None
        resolved_operation_id = operation_id or new_id("provider-operation")
        capture_id = new_id("provider-capture")
        directory = (
            self._session_directory(session_id)
            / "provider"
            / (
                _safe_segment(resolved_operation_id, fallback="operation")
                + "__"
                + _safe_segment(capture_id, fallback="capture")
            )
        )
        with self._lock:
            directory.mkdir(parents=True, exist_ok=False)
            with suppress(OSError):
                os.chmod(directory, 0o700)
            self._write_json(
                directory / "request.json",
                {
                    "captureId": capture_id,
                    "sessionId": session_id,
                    "operationId": resolved_operation_id,
                    "provider": provider,
                    "model": model,
                    "purpose": purpose or "unknown",
                    "capturedAt": utc_now(),
                    "httpHeadersCaptured": False,
                    "request": request,
                },
            )
        return ProviderCapture(
            recorder=self,
            directory=directory,
            capture_id=capture_id,
            session_id=session_id,
            operation_id=resolved_operation_id,
            provider=provider,
            model=model,
            purpose=purpose or "unknown",
            started_monotonic=time.perf_counter(),
        )

    def record_event(
        self,
        *,
        session_id: str | None,
        stream: str,
        event: dict[str, Any],
    ) -> None:
        if not self.enabled or not session_id:
            return
        path = self._session_directory(session_id) / (
            _safe_segment(stream, fallback="events") + ".jsonl"
        )
        self._append_jsonl(
            path,
            {
                "capturedAt": utc_now(),
                "bootOffsetMs": round(
                    (time.perf_counter() - self.started_monotonic) * 1000
                ),
                "event": event,
            },
        )

    def _session_directory(self, session_id: str) -> Path:
        directory = self.boot_directory / _safe_segment(
            session_id,
            fallback="session",
        )
        with self._lock:
            directory.mkdir(parents=True, exist_ok=True)
            with suppress(OSError):
                os.chmod(directory, 0o700)
        return directory

    def _append_jsonl(self, path: Path, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False, default=str)
        with self._lock:
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized + "\n")
            with suppress(OSError):
                os.chmod(path, 0o600)

    def _write_json(self, path: Path, value: Any) -> None:
        with self._lock:
            _write_json(path, value)
