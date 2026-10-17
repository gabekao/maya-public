from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Any

DELIVERY_TAG_OPEN = "<MAYA_DELIVERY_V3>"
DELIVERY_TAG_CLOSE = "</MAYA_DELIVERY_V3>"
LEGACY_DELIVERY_TAG_OPEN = "<MAYA_DELIVERY_V2>"
LEGACY_DELIVERY_TAG_CLOSE = "</MAYA_DELIVERY_V2>"
MAX_DELIVERY_HEADER_CHARS = 2048
DELIVERY_HEADER_TIMEOUT_SECONDS = 0.35
MAX_INLINE_CONTROL_CHARS = 160

STANCE_VALUES = {
    "neutral",
    "bright",
    "playful",
    "dry",
    "warm",
    "tender",
    "concerned",
    "steady",
    "firm",
    "raw",
    "subdued",
    "uncertain",
    "tired",
}
PACE_VALUES = {"slow", "measured", "natural", "brisk"}
PAUSE_VALUES = {"light", "natural", "deliberate"}
DELIVERY_PLAN_FIELDS = {
    "stance",
    "pace",
    "energy",
    "warmth",
    "tension",
    "pauses",
}
BREAK_DURATIONS_MS = {
    "micro": 120,
    "beat": 320,
    "held": 700,
    "restart": 100,
}
MAX_BREAK_EVENTS = 6
MAX_HELD_EVENTS = 1
MAX_INSERTED_SILENCE_MS = 2500

_BREAK_PATTERN = re.compile(r'^<MAYA_BREAK\s+kind="(micro|beat|held|restart)"\s*/>$')
_DELIVERY_OPEN_PATTERN = re.compile(
    r"^<MAYA(?:[_\s-]+)DELIVERY(?=[_\s>-])[^>]*>$",
    re.IGNORECASE,
)
_DELIVERY_INLINE_TAG_PATTERN = re.compile(
    r"</?MAYA(?:[_\s-]+)DELIVERY(?=[_\s>-])[^>]*>",
    re.IGNORECASE,
)
_ELLIPSIS_PATTERN = re.compile(r"\.{3}|…")
_INLINE_CONTROL_PREFIXES = ("<MAYA", "</MAYA")
_DELIVERY_FIELD_PATTERN = re.compile(
    r'"(?:stance|pace|energy|warmth|tension|pauses)"\s*:\s*'
    r'(?:"(?:[^"\\]|\\.)*"|-?\d+)'
)


@dataclass(frozen=True, slots=True)
class DeliveryPlan:
    stance: str = "neutral"
    pace: str = "natural"
    energy: int = 2
    warmth: int = 2
    tension: int = 1
    pauses: str = "natural"

    @classmethod
    def neutral(cls) -> DeliveryPlan:
        return cls()

    @classmethod
    def from_value(cls, value: Any) -> DeliveryPlan:
        if not isinstance(value, dict):
            return cls.neutral()
        stance = str(value.get("stance") or "neutral").strip().lower()
        pace = str(value.get("pace") or "natural").strip().lower()
        pauses = str(value.get("pauses") or "natural").strip().lower()
        return cls(
            stance=stance if stance in STANCE_VALUES else "neutral",
            pace=pace if pace in PACE_VALUES else "natural",
            energy=_bounded_level(value.get("energy"), 2),
            warmth=_bounded_level(value.get("warmth"), 2),
            tension=_bounded_level(value.get("tension"), 1),
            pauses=pauses if pauses in PAUSE_VALUES else "natural",
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PerformanceEvent:
    kind: str
    anchor: int
    duration_ms: int
    source: str = "explicit"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "anchor": self.anchor,
            "durationMs": self.duration_ms,
            "source": self.source,
        }


DELIVERY_AUTHORING_PROMPT = f"""SPOKEN_DELIVERY_ENVELOPE_V3
This response will be spoken by Maya using the fixed Ryan voice. Start the
response with exactly one compact JSON object wrapped in these tags:
{DELIVERY_TAG_OPEN}{{"stance":"neutral","pace":"natural","energy":2,"warmth":2,"tension":1,"pauses":"natural"}}{DELIVERY_TAG_CLOSE}

Then write only the exact words Maya should say. The tagged record and the
optional inline break controls below are hidden runtime direction. Never mention
them and never put other stage directions in the response. The normal content
channel is forwarded to the user in real time: never put analysis, rationale,
planning, commentary about the user, or phrases such as "let me respond" before
the tagged record. Keep private thought in the provider reasoning channel only.

Allowed stance values: {", ".join(sorted(STANCE_VALUES))}.
Allowed pace values: {", ".join(sorted(PACE_VALUES))}.
energy, warmth, and tension are integers from 0 through 4.
Allowed pauses values: {", ".join(sorted(PAUSE_VALUES))}.

You may place these exact controls between spoken words:
<MAYA_BREAK kind="micro"/> for a very quick 120ms catch;
<MAYA_BREAK kind="beat"/> for a thoughtful 320ms beat;
<MAYA_BREAK kind="held"/> for one rare 700ms held silence; and
<MAYA_BREAK kind="restart"/> immediately after an authored false-start cutoff.

Use no more than six controls, no more than one held control, and keep total
silence sparse. Literal ellipses already receive a beat, so do not place another
break directly beside an ellipsis. Bridges may use only one micro or beat.
Preserve authored spoken words and encode delivery parameters in the tagged JSON.
Never place additional prose, Markdown, or code around the tagged JSON."""

SPOKEN_CONTENT_GATE_PROMPT = f"""AUDIBLE_CONTENT_GATE
Your normal content channel is immediately user-visible and may be synthesized
before the response finishes. Its first non-whitespace characters must be
{DELIVERY_TAG_OPEN}. Do not put rationale, analysis, planning, a description of
what the user said, or commentary about how you will respond in that channel.
After the hidden delivery envelope, emit only Maya's exact audible words."""

class DeliveryEnvelopeParser:
    """Strip the hidden V3 envelope and inline controls from a text stream."""

    def __init__(
        self,
        *,
        require_envelope: bool = False,
        header_timeout_seconds: float = DELIVERY_HEADER_TIMEOUT_SECONDS,
    ) -> None:
        self._header_buffer = ""
        self._inline_buffer = ""
        self._inline_envelope_depth = 0
        self._discarding_inline_control = False
        self._header_resolved = False
        self._header_started_at: float | None = None
        self._header_deadline_expired = False
        self._header_timeout_seconds = max(0.0, float(header_timeout_seconds))
        self._require_envelope = require_envelope
        self._visible_chars = 0
        self._events: list[PerformanceEvent] = []
        self._inserted_silence_ms = 0
        self.discarded_preamble = ""
        self.output_contract_invalid = False
        self.plan = DeliveryPlan.neutral()
        self.delivery_plan_authored = False
        self.delivery_plan_source: str | None = None
        self.deepseek_header_valid: bool | None = None

    @property
    def performance_events(self) -> list[dict[str, Any]]:
        return [event.as_dict() for event in self._events]

    @property
    def header_deadline_remaining(self) -> float | None:
        """Seconds until an optional header loses delivery authority.

        ``None`` means either that no content has arrived yet or that the header
        decision is already final. The caller may keep awaiting provider events
        in both cases without imposing a whole-answer deadline.
        """

        if (
            self._header_resolved
            or self._header_deadline_expired
            or self._header_started_at is None
        ):
            return None
        elapsed = monotonic() - self._header_started_at
        return max(0.0, self._header_timeout_seconds - elapsed)

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if not self._header_resolved:
            if self._header_started_at is None:
                self._header_started_at = monotonic()
            text = self._feed_header(text)
            if not text:
                return ""
        return self._feed_inline(text)

    def expire_header(self) -> str:
        """Make the delivery decision neutral without cancelling the stream.

        A slow prefix can still finish later so its control bytes remain hidden,
        but it can no longer override the neutral deadline plan. If the buffered
        bytes already contain a safely identifiable prose suffix, release that
        suffix immediately.
        """

        if self._header_resolved or self._header_deadline_expired:
            return ""
        self._header_deadline_expired = True
        self._use_neutral_fallback()
        recovered, safe = _recover_incomplete_delivery_header(self._header_buffer)
        if not safe:
            return ""
        self._header_buffer = ""
        self._header_resolved = True
        return self._feed_inline(recovered.lstrip("\r\n"))

    def finish(self) -> str:
        released = ""
        if not self._header_resolved:
            if self._require_envelope:
                self.discarded_preamble += self._header_buffer
                self._header_buffer = ""
                self._header_resolved = True
                self._use_neutral_fallback()
                self.output_contract_invalid = True
            else:
                released = self._release_default_header(strip_control=True)
        if released:
            released = self._feed_inline(released)
        if self._inline_buffer:
            if (
                self._inline_envelope_depth == 0
                and not self._discarding_inline_control
                and not self._inline_buffer.upper().startswith(("<MAYA", "</MAYA"))
            ):
                tail = self._inline_buffer
                self._inline_buffer = ""
                self._visible_chars += len(tail)
                released += tail
            else:
                # An incomplete Maya control is hidden rather than leaked.
                self._inline_buffer = ""
        return released

    def all_performance_events(self, visible_text: str) -> list[dict[str, Any]]:
        """Return explicit events plus deterministic ellipsis beats."""

        events = list(self._events)
        inserted_silence_ms = sum(event.duration_ms for event in events)
        for match in _ELLIPSIS_PATTERN.finditer(visible_text):
            if len(events) >= MAX_BREAK_EVENTS:
                break
            anchor = match.end()
            if any(
                event.source == "explicit" and match.start() - 1 <= event.anchor <= match.end() + 1
                for event in events
            ):
                continue
            duration_ms = BREAK_DURATIONS_MS["beat"]
            if inserted_silence_ms + duration_ms > MAX_INSERTED_SILENCE_MS:
                continue
            events.append(
                PerformanceEvent(
                    kind="beat",
                    anchor=anchor,
                    duration_ms=duration_ms,
                    source="ellipsis",
                )
            )
            inserted_silence_ms += duration_ms
        events.sort(key=lambda event: (event.anchor, event.source != "explicit"))
        return [event.as_dict() for event in events]

    def _feed_header(self, text: str) -> str:
        self._header_buffer += text
        self._header_buffer = self._header_buffer.lstrip()
        candidates = (
            (DELIVERY_TAG_OPEN, DELIVERY_TAG_CLOSE),
            (LEGACY_DELIVERY_TAG_OPEN, LEGACY_DELIVERY_TAG_CLOSE),
        )
        if self._require_envelope and not any(
            self._header_buffer.startswith(opening) for opening, _closing in candidates
        ):
            matches = [
                (self._header_buffer.find(opening), opening)
                for opening, _closing in candidates
                if self._header_buffer.find(opening) >= 0
            ]
            if matches:
                marker_at, _opening = min(matches, key=lambda match: match[0])
                self.discarded_preamble += self._header_buffer[:marker_at]
                self._header_buffer = self._header_buffer[marker_at:]
            elif len(self._header_buffer) >= MAX_DELIVERY_HEADER_CHARS:
                return self._release_default_header(strip_control=True)
            else:
                return ""
        if any(opening.startswith(self._header_buffer) for opening, _closing in candidates):
            return ""
        for opening, closing in candidates:
            if not self._header_buffer.startswith(opening):
                continue
            close_at = self._header_buffer.find(closing)
            if close_at < 0:
                recovered, safe = _recover_incomplete_delivery_header(
                    self._header_buffer
                )
                if safe:
                    self._header_buffer = ""
                    self._header_resolved = True
                    self._use_neutral_fallback()
                    return recovered.lstrip("\r\n")
                if len(self._header_buffer) >= MAX_DELIVERY_HEADER_CHARS:
                    return self._release_default_header(strip_control=True)
                return ""
            raw_json = self._header_buffer[len(opening) : close_at]
            try:
                authored_plan = json.loads(raw_json)
                if (
                    _is_complete_delivery_plan(authored_plan)
                    and not self._header_deadline_expired
                ):
                    self.plan = DeliveryPlan.from_value(authored_plan)
                    self.delivery_plan_authored = True
                    self.delivery_plan_source = "deepseek"
                    self.deepseek_header_valid = True
                else:
                    self._use_neutral_fallback()
            except (TypeError, ValueError, json.JSONDecodeError):
                self._use_neutral_fallback()
            remainder = self._header_buffer[close_at + len(closing) :]
            self._header_buffer = ""
            self._header_resolved = True
            return remainder.lstrip("\r\n")
        return self._release_default_header(
            strip_control=len(self._header_buffer) >= MAX_DELIVERY_HEADER_CHARS
        )

    def _feed_inline(self, text: str) -> str:
        self._inline_buffer += text
        output: list[str] = []
        while self._inline_buffer:
            if self._inline_envelope_depth:
                self._discard_envelope_content()
                if self._inline_envelope_depth:
                    break
                continue
            if self._discarding_inline_control:
                close_at = self._inline_buffer.find(">")
                if close_at < 0:
                    self._inline_buffer = ""
                    break
                self._inline_buffer = self._inline_buffer[close_at + 1 :]
                self._discarding_inline_control = False
                continue
            marker_at = self._inline_buffer.find("<")
            if marker_at < 0:
                chunk = self._inline_buffer
                self._inline_buffer = ""
                output.append(chunk)
                self._visible_chars += len(chunk)
                break
            if marker_at > 0:
                chunk = self._inline_buffer[:marker_at]
                self._inline_buffer = self._inline_buffer[marker_at:]
                output.append(chunk)
                self._visible_chars += len(chunk)
                continue
            if any(
                prefix.startswith(self._inline_buffer.upper())
                for prefix in _INLINE_CONTROL_PREFIXES
            ):
                break
            if not self._inline_buffer.upper().startswith(_INLINE_CONTROL_PREFIXES):
                output.append("<")
                self._inline_buffer = self._inline_buffer[1:]
                self._visible_chars += 1
                continue
            close_at = self._inline_buffer.find(">")
            if close_at < 0:
                if len(self._inline_buffer) <= MAX_INLINE_CONTROL_CHARS:
                    break
                self._inline_buffer = ""
                self._discarding_inline_control = True
                break
            raw_control = self._inline_buffer[: close_at + 1]
            self._inline_buffer = self._inline_buffer[close_at + 1 :]
            if _DELIVERY_OPEN_PATTERN.fullmatch(raw_control):
                self._inline_envelope_depth = 1
                continue
            match = _BREAK_PATTERN.fullmatch(raw_control)
            if match:
                self._accept_break(match.group(1))
            # Every other MAYA_* control is deliberately stripped.
        return "".join(output)

    def _discard_envelope_content(self) -> None:
        """Discard a misplaced delivery block, including nested blocks."""

        while self._inline_buffer and self._inline_envelope_depth:
            match = _DELIVERY_INLINE_TAG_PATTERN.search(self._inline_buffer)
            if match is not None:
                marker = match.group(0)
                self._inline_buffer = self._inline_buffer[match.end() :]
                if marker.startswith("</"):
                    self._inline_envelope_depth -= 1
                else:
                    self._inline_envelope_depth += 1
                continue
            marker_at = self._inline_buffer.rfind("<")
            tail = self._inline_buffer[marker_at:] if marker_at >= 0 else ""
            folded = tail.casefold()
            prefixes = (
                "<maya_delivery",
                "</maya_delivery",
                "<maya delivery",
                "</maya delivery",
                "<maya-delivery",
                "</maya-delivery",
            )
            self._inline_buffer = (
                tail
                if any(
                    folded.startswith(prefix) or prefix.startswith(folded) for prefix in prefixes
                )
                else ""
            )
            break

    def _accept_break(self, kind: str) -> None:
        duration_ms = BREAK_DURATIONS_MS[kind]
        if len(self._events) >= MAX_BREAK_EVENTS:
            return
        if self._events and self._events[-1].anchor == self._visible_chars:
            return
        if kind == "held" and any(event.kind == "held" for event in self._events):
            return
        if self._inserted_silence_ms + duration_ms > MAX_INSERTED_SILENCE_MS:
            return
        self._events.append(
            PerformanceEvent(
                kind=kind,
                anchor=self._visible_chars,
                duration_ms=duration_ms,
            )
        )
        self._inserted_silence_ms += duration_ms

    def _release_default_header(self, *, strip_control: bool = False) -> str:
        released = self._header_buffer
        self._header_buffer = ""
        self._header_resolved = True
        self._use_neutral_fallback()
        if self._require_envelope:
            self.discarded_preamble += released
            self.output_contract_invalid = True
            return ""
        if strip_control:
            recovered, safe = _recover_incomplete_delivery_header(released)
            if safe:
                released = recovered
            elif any(
                released.startswith(opening)
                for opening in (DELIVERY_TAG_OPEN, LEGACY_DELIVERY_TAG_OPEN)
            ):
                self.discarded_preamble += released
                released = ""
                self._discarding_inline_control = True
        # The stateful inline parser performs control stripping. In particular,
        # it can safely retain a dangling delivery block across later chunks.
        return released.lstrip("\r\n")

    def _use_neutral_fallback(self) -> None:
        self.plan = DeliveryPlan.neutral()
        self.delivery_plan_authored = False
        self.delivery_plan_source = "neutral_deadline"
        self.deepseek_header_valid = False


def parse_delivery_json(raw: str | None) -> DeliveryPlan:
    if not raw:
        return DeliveryPlan.neutral()
    try:
        return DeliveryPlan.from_value(json.loads(raw))
    except (TypeError, ValueError, json.JSONDecodeError):
        return DeliveryPlan.neutral()


def _recover_incomplete_delivery_header(value: str) -> tuple[str, bool]:
    """Return a safely identifiable prose suffix from an unclosed header.

    A compact header is one JSON object on one line. A decoded object, a closing
    brace, or the first newline therefore establishes a control/prose boundary.
    When no such boundary exists, retaining the buffer is safer than either
    speaking control bytes or guessing away authored prose.
    """

    for opening in (DELIVERY_TAG_OPEN, LEGACY_DELIVERY_TAG_OPEN):
        if not value.startswith(opening):
            continue
        payload = value[len(opening) :]
        stripped_payload = payload.lstrip()
        try:
            _plan, end = json.JSONDecoder().raw_decode(stripped_payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            for separator in ("\r\n", "\n", "\r"):
                if separator in payload:
                    return payload.split(separator, 1)[1], True
            close_brace_at = payload.find("}")
            if close_brace_at >= 0:
                return payload[close_brace_at + 1 :], True
            prose_start = _prose_after_malformed_delivery_fields(payload)
            if prose_start is not None:
                return payload[prose_start:], True
            return "", False
        remainder = stripped_payload[end:]
        if not remainder:
            return "", False
        for closing in (DELIVERY_TAG_CLOSE, LEGACY_DELIVERY_TAG_CLOSE):
            if remainder.startswith(closing):
                return remainder[len(closing) :], True
            if closing.startswith(remainder):
                return "", False
        return remainder, True
    return value, True


def _prose_after_malformed_delivery_fields(payload: str) -> int | None:
    """Find prose immediately following a recognizable malformed plan prefix."""

    matches = list(_DELIVERY_FIELD_PATTERN.finditer(payload))
    if not matches:
        return None
    tail_start = matches[-1].end()
    cursor = tail_start
    while cursor < len(payload) and payload[cursor].isspace():
        cursor += 1
    if cursor < len(payload) and payload[cursor] == ",":
        cursor += 1
        while cursor < len(payload) and payload[cursor].isspace():
            cursor += 1
    if cursor >= len(payload):
        return None
    candidate = payload[cursor:]
    for field in DELIVERY_PLAN_FIELDS:
        field_token = f'"{field}"'
        if field_token.startswith(candidate) or candidate.startswith(field_token):
            return None
    for closing in (DELIVERY_TAG_CLOSE, LEGACY_DELIVERY_TAG_CLOSE):
        if closing.startswith(candidate):
            return None
    return cursor


def suggest_delivery_plan(text: str) -> DeliveryPlan:
    """Conservative fallback for runtime-authored text without an envelope."""

    normalized = " ".join(str(text).lower().split())
    if any(token in normalized for token in ("i'm sorry", "that hurts", "i hear you")):
        return DeliveryPlan(
            stance="tender",
            pace="measured",
            energy=1,
            warmth=4,
            tension=1,
            pauses="deliberate",
        )
    if any(token in normalized for token in ("be careful", "need to stop", "not okay")):
        return DeliveryPlan(
            stance="firm",
            pace="measured",
            energy=2,
            warmth=2,
            tension=2,
            pauses="deliberate",
        )
    if any(token in normalized for token in ("i'm not sure", "maybe", "i think")):
        return DeliveryPlan(
            stance="uncertain",
            pace="measured",
            energy=1,
            warmth=2,
            tension=2,
            pauses="deliberate",
        )
    if any(token in normalized for token in ("honestly", "the truth is", "fuck")):
        return DeliveryPlan(
            stance="raw",
            pace="natural",
            energy=2,
            warmth=2,
            tension=2,
            pauses="natural",
        )
    if any(token in normalized for token in ("exactly", "nice", "good", "yes")):
        return DeliveryPlan(
            stance="bright",
            pace="brisk",
            energy=3,
            warmth=3,
            tension=0,
            pauses="light",
        )
    if any(token in normalized for token in ("obviously", "apparently", "of course")):
        return DeliveryPlan(
            stance="dry",
            pace="natural",
            energy=2,
            warmth=2,
            tension=0,
            pauses="light",
        )
    return DeliveryPlan.neutral()


def _bounded_level(value: Any, fallback: int) -> int:
    try:
        level = int(value)
    except (TypeError, ValueError):
        return fallback
    return max(0, min(4, level))


def _is_complete_delivery_plan(value: Any) -> bool:
    """Whether an authored envelope fully satisfies the closed V3 contract."""

    if not isinstance(value, dict) or set(value) != DELIVERY_PLAN_FIELDS:
        return False
    if value["stance"] not in STANCE_VALUES:
        return False
    if value["pace"] not in PACE_VALUES or value["pauses"] not in PAUSE_VALUES:
        return False
    return all(
        isinstance(value[field], int)
        and not isinstance(value[field], bool)
        and 0 <= value[field] <= 4
        for field in ("energy", "warmth", "tension")
    )
