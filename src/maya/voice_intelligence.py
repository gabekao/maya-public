from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from maya.delivery import DeliveryEnvelopeParser, DeliveryPlan
from maya.util import new_id

if TYPE_CHECKING:
    from maya.runtime import Runtime

_WORD = re.compile(
    r"\d+(?:\.\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)*",
    re.UNICODE,
)
_PROTECTED = re.compile(
    r"\b(?:[a-z]+n['’]t|ain['’]t|no|not|never|neither|nor|none|"
    r"nothing|nobody|nowhere|unless|except|"
    r"without|hardly|barely|rarely|scarcely|"
    r"can't|cannot|won't|don't|doesn't|didn't|isn't|aren't|wasn't|"
    r"weren't|hasn't|haven't|hadn't|couldn't|shouldn't|wouldn't|"
    r"mustn't|needn't|\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SPELLED_NUMBER = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|billion|trillion|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|"
    r"sixteenth|seventeenth|eighteenth|nineteenth|twentieth|"
    r"thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|"
    r"ninetieth|hundredth|thousandth|millionth|half|quarter|"
    r"couple|dozen)\b",
    re.IGNORECASE,
)
_UNIT = re.compile(
    r"\b(?:mm|cm|m|km|in|ft|yd|mi|mg|g|kg|oz|lb|ml|l|"
    r"hz|khz|mhz|ghz|kb|mb|gb|tb|percent|percentage|degrees?|"
    r"celsius|fahrenheit|dollars?|euros?|pounds?)\b|[%$€£°]",
    re.IGNORECASE,
)
_TEMPORAL = re.compile(
    r"\b(?:today|tomorrow|yesterday|tonight|morning|afternoon|evening|"
    r"noon|midnight|now|soon|immediately|before|after|during|until|"
    r"since|next|last|ago|later|earlier|daily|weekly|monthly|yearly|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|decades?|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|"
    r"oct|nov|dec|\d{1,2}:\d{2}|a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_PIVOT = re.compile(
    r"\b(?:actually|wait|never\s*mind|scratch\s+that|I\s+mean|"
    r"correction|take\s+(?:it|that)\s+back|forget\s+that|"
    r"cancel\s+that|don't\s+answer|do\s+not\s+answer|stop)\b",
    re.IGNORECASE,
)
_COMMITMENT = re.compile(
    r"\b(?:you\s+(?:should|could|need\s+to|must|might\s+want\s+to|"
    r"may\s+want\s+to)|why\s+don't\s+you|have\s+you\s+tried|"
    r"I\s+promise|I(?:'|’)ll\s+(?!need\b)|I\s+will\s+(?!need\b)|"
    r"I\s+(?:fully\s+|completely\s+|totally\s+|absolutely\s+|"
    r"strongly\s+)?agree|"
    r"you(?:'re|\s+are)\s+(?:absolutely\s+|completely\s+|totally\s+)?right|"
    r"(?:that|it|this)\s+sounds\s+like|the\s+answer\s+is|"
    r"(?:that|this)\s+means|I\s+recommend|my\s+advice|"
    r"definitely|certainly|absolutely|exactly|for\s+sure|no\s+doubt|"
    r"diagnos(?:e|is)|buy|sell|take\s+\d+)\b",
    re.IGNORECASE,
)
_DISFLUENCY = re.compile(
    r"\b(?:uh|um|erm|hmm)\b|\b([A-Za-z]{1,4})[-—]\1",
    re.IGNORECASE,
)
_SAFE_ACKNOWLEDGMENT = re.compile(
    r"^(?:okay|got it|I hear you|I(?:'m| am) following|"
    r"I(?:'m| am) with you|I see what you mean|"
    r"I have the shape of (?:it|that)|that gives me the shape of it)"
    r"[.!?…]*$",
    re.IGNORECASE,
)
_SAFE_REFLECTION = re.compile(
    r"^(?:(?:okay|got it|I hear you)[.!?…—,:;\s]+)?"
    r"(?:so[,…—,:;\s]+)?"
    r"(?:you(?:'re| are)\s+(?:saying|thinking|wondering|asking|trying|"
    r"working|looking|weighing|considering|describing|distinguishing)|"
    r"what I(?:'m| am) hearing is)\b",
    re.IGNORECASE,
)
_SAFE_DELIBERATION = re.compile(
    r"^(?:(?:okay|got it|I hear you)[.!?…—,:;\s]+)?"
    r"(?:well[,…—,:;\s]+)?"
    r"(?:let me\s+(?:think|work|check|calculate|look)|"
    r"give me\s+(?:a|one)\s+(?:second|moment|minute)"
    r"(?:\s+to\s+(?:think|work|check|calculate|look))?|"
    r"I(?:'ll| will)\s+need\s+to\s+(?:think|work|check|calculate|look)|"
    r"I need\s+(?:a\s+(?:second|moment|minute)\s+)?to\s+"
    r"(?:think|work|check|calculate|look))"
    r"(?:\s+(?:about|at|into|through|over)\s+(?:that|this|it)|"
    r"\s+(?:that|this|it)\s+(?:through|over|out)|"
    r"\s+carefully)*[.!?…]*$",
    re.IGNORECASE,
)
_BRIDGE_META_TOKENS = {
    "a",
    "am",
    "an",
    "and",
    "are",
    "asking",
    "be",
    "being",
    "but",
    "considering",
    "describing",
    "distinguishing",
    "for",
    "got",
    "hear",
    "hearing",
    "i",
    "in",
    "is",
    "it",
    "looking",
    "mean",
    "of",
    "okay",
    "on",
    "or",
    "saying",
    "so",
    "that",
    "the",
    "thinking",
    "this",
    "to",
    "trying",
    "weighing",
    "what",
    "with",
    "wondering",
    "working",
    "you",
    "your",
    "you're",
}


@dataclass(slots=True)
class VoiceBridgeCandidate:
    operation_id: str
    basis: str
    kind: str
    text: str
    delivery_plan: DeliveryPlan
    performance_events: list[dict[str, Any]]
    provider: str
    model: str
    raw_text: str


class VoiceBridgeCoordinator:
    """Makes and validates one non-canonical bridge from stable live ASR."""

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.last_outcome_reason = "not_started"

    async def prepare(
        self,
        session_id: str,
        stable_transcript: str,
        *,
        operation_id: str | None = None,
    ) -> VoiceBridgeCandidate | None:
        self.last_outcome_reason = "ineligible"
        basis = " ".join(stable_transcript.split())
        if len(_WORD.findall(basis)) < 8 and len(basis) < 24:
            self.last_outcome_reason = "hypothesis_too_short"
            return None
        session = self.runtime.sessions.get(session_id)
        if session is None or session["status"] != "active":
            self.last_outcome_reason = "session_unavailable"
            return None
        brain_key = str(session["conversationBrain"])
        agent = self.runtime.conversation_agents[brain_key]
        provider = agent.brain
        if not provider.configured:
            self.last_outcome_reason = "author_unavailable"
            return None
        compiled = self.runtime.context.compile_voice_bridge(session_id, basis)
        operation_id = operation_id or new_id("voice-bridge")
        provider_name = "deepseek" if brain_key == "deepseek" else "z.ai"
        self.runtime.context.log_disclosure(
            self.runtime.database,
            session_id=session_id,
            provider=provider_name,
            purpose="voice_bridge_speculation",
            identity_hash=compiled["identityHash"],
            memory_ids=compiled["memoryIds"],
            source_ids=compiled["sourceIds"],
        )
        chunks: list[str] = []
        provider_options: dict[str, Any] = {
            "tools": None,
            "reasoning": {"type": "disabled", "effort": None},
            "web_search": None,
            "max_output_tokens": 160,
            "usage_context": {
                "session_id": session_id,
                "turn_id": None,
                "purpose": "voice_bridge_speculation",
                "operation_id": operation_id,
            },
        }
        if getattr(provider, "supports_output_contracts", False):
            provider_options["output_contract"] = "voice_bridge_v1"
        self.runtime.context.record_memory_treads(
            compiled,
            tread_kind="conversation",
            operation_id=operation_id,
            session_id=session_id,
            provider=provider_name,
            purpose="voice_bridge_speculation",
        )
        async for event in provider.stream(
            compiled["messages"],
            **provider_options,
        ):
            if event.type == "text_delta":
                chunks.append(str(event.data.get("text") or ""))
            elif event.type == "error":
                self.last_outcome_reason = str(
                    event.data.get("code") or "author_error"
                )
                return None
        raw = "".join(chunks).strip()
        payload = _json_object(raw)
        if payload is None:
            self.last_outcome_reason = "invalid_json"
            return None
        kind = str(payload.get("kind") or "none").strip().lower()
        if kind not in {"reflect", "deliberate", "none"}:
            self.last_outcome_reason = "invalid_kind"
            return None
        if kind == "none":
            self.last_outcome_reason = "author_chose_none"
            return None
        marked_text = str(payload.get("text") or "").strip()
        parser = DeliveryEnvelopeParser()
        visible = (parser.feed(marked_text) + parser.finish()).strip()
        events = parser.all_performance_events(visible)
        if not self._safe_bridge(kind, visible, basis, events):
            self.last_outcome_reason = "unsafe_bridge"
            return None
        delivery = DeliveryPlan.from_value(payload.get("deliveryPlan"))
        self.last_outcome_reason = "prepared"
        return VoiceBridgeCandidate(
            operation_id=operation_id,
            basis=basis,
            kind=kind,
            text=visible,
            delivery_plan=delivery,
            performance_events=events,
            provider=provider_name,
            model=str(getattr(provider, "model", brain_key)),
            raw_text=marked_text,
        )

    @staticmethod
    def validate_endpoint(
        candidate: VoiceBridgeCandidate,
        final_transcript: str,
        *,
        asr_reset: bool = False,
    ) -> tuple[bool, str]:
        if asr_reset:
            return False, "asr_reset"
        final = " ".join(final_transcript.split())
        basis_tokens = [token.casefold() for token in _WORD.findall(candidate.basis)]
        final_tokens = [token.casefold() for token in _WORD.findall(final)]
        if not basis_tokens or not final_tokens:
            return False, "empty_basis"
        prefix = final_tokens[: len(basis_tokens)]
        if prefix != basis_tokens:
            return False, "basis_diverged"
        if _PIVOT.search(final):
            return False, "late_pivot"
        return True, "accepted"

    @staticmethod
    def _safe_bridge(
        kind: str,
        text: str,
        basis: str,
        events: list[dict[str, Any]],
    ) -> bool:
        words = _WORD.findall(text)
        if not text or len(words) > 40:
            return False
        sentence_count = len(re.findall(r"[.!?]+(?:\s|$)", text))
        if sentence_count > 2:
            return False
        if len(events) > 1 or any(event.get("kind") not in {"micro", "beat"} for event in events):
            return False
        if _COMMITMENT.search(text) or "http://" in text or "https://" in text:
            return False
        if _DISFLUENCY.search(text):
            return False
        if not _bridge_kind_is_closed(kind, text, basis):
            return False
        bridge_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
        basis_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", basis))
        if not bridge_numbers.issubset(basis_numbers):
            return False
        return not (
            kind == "deliberate"
            and not re.search(
                r"\b(?:let me|give me|I need|I'll need|work|think|check|calculate)\b",
                text,
                re.IGNORECASE,
            )
        )


def _bridge_kind_is_closed(kind: str, text: str, basis: str) -> bool:
    normalized = " ".join(text.split())
    if kind == "deliberate":
        return bool(_SAFE_DELIBERATION.fullmatch(normalized))
    if kind != "reflect":
        return False
    if _SAFE_ACKNOWLEDGMENT.fullmatch(normalized):
        return True
    if not _SAFE_REFLECTION.match(normalized):
        return False
    basis_tokens = {token.casefold() for token in _WORD.findall(basis)}
    introduced = {
        token.casefold()
        for token in _WORD.findall(normalized)
        if token.casefold() not in _BRIDGE_META_TOKENS and token.casefold() not in basis_tokens
    }
    return not introduced


class TranscriptSupervisor:
    """Adjudicates only lexical/material disagreement between two local ASRs."""

    def __init__(self, runtime: Runtime):
        self.runtime = runtime

    async def decide(
        self,
        session_id: str,
        user_turn_id: str,
        fast_text: str,
        whisper_text: str,
    ) -> dict[str, Any]:
        accepted_aliases = self.accepted_aliases()
        change_class = classify_transcript_change(
            fast_text,
            whisper_text,
            accepted_aliases=accepted_aliases,
        )
        if change_class == "surface":
            return {
                "decision": "use_whisper",
                "text": whisper_text,
                "changeClass": "surface",
                "confidence": 1.0,
                "repairNeeded": False,
                "ambiguousSpans": [],
                "clarificationQuestion": None,
            }
        if self.runtime.sessions.get(session_id) is None:
            raise KeyError(session_id)
        # Voice authorship is intentionally independent of the typed-chat model
        # selector. DeepSeek remains the sole authoritative voice brain for
        # transcript adjudication as well as the final answer and any repair.
        brain_key = "deepseek"
        agent = self.runtime.conversation_agents[brain_key]
        provider = agent.brain
        if not provider.configured:
            return {
                "decision": "ask_user",
                "text": fast_text,
                "changeClass": change_class,
                "confidence": 0.0,
                "repairNeeded": False,
                "ambiguousSpans": [],
                "clarificationQuestion": (
                    "I may have misheard that—could you repeat the part that changed?"
                ),
            }
        recent = self.runtime.sessions.turns(session_id)[-8:]
        prompt = [
            {
                "role": "system",
                "content": (
                    "VOICE_TRANSCRIPT_ADJUDICATION\n"
                    "Choose the most faithful transcript of one user utterance. "
                    "Conversation and accepted names are context, not permission to "
                    "invent meaning. Return JSON only: decision is keep_fast, "
                    "use_whisper, corrected, or ask_user; include text, changeClass, "
                    "confidence from 0 to 1, repairNeeded, ambiguousSpans, and an "
                    "optional exact clarificationQuestion. repairNeeded is true only "
                    "when the already-authored assistant response would be misleading, "
                    "nonresponsive, or unsafe under the selected transcript; it is "
                    "false when both candidates support the same response. A corrected "
                    "substantive token must occur in one candidate or be an established "
                    "proper name in context. "
                    "Never answer the utterance."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "fast": fast_text,
                        "whisper": whisper_text,
                        "recentConversation": [
                            {
                                "role": turn["role"],
                                "content": turn["content"],
                            }
                            for turn in recent
                        ],
                        "acceptedLocalAliases": accepted_aliases,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        operation_id = new_id("transcript-supervisor")
        self.runtime.context.log_disclosure(
            self.runtime.database,
            session_id=session_id,
            provider="deepseek",
            purpose="voice_transcript_adjudication",
            identity_hash=None,
            memory_ids=[],
            source_ids=[],
        )
        chunks: list[str] = []
        async for event in provider.stream(
            prompt,
            tools=None,
            reasoning={"type": "disabled", "effort": None},
            web_search=None,
            max_output_tokens=256,
            usage_context={
                "session_id": session_id,
                "turn_id": user_turn_id,
                "purpose": "voice_transcript_adjudication",
                "operation_id": operation_id,
            },
        ):
            if event.type == "text_delta":
                chunks.append(str(event.data.get("text") or ""))
            elif event.type == "error":
                break
        result = _json_object("".join(chunks))
        return _validate_transcript_decision(
            result,
            fast_text,
            whisper_text,
            fallback_class=change_class,
            accepted_aliases=accepted_aliases,
        )

    def accepted_aliases(self) -> list[str]:
        with self.runtime.database.connect() as connection:
            try:
                rows = connection.execute(
                    """
                    SELECT DISTINCT alias_text
                    FROM memory_graph_retrieval_aliases
                    WHERE alias_kind IN (
                        'name', 'nickname', 'handle', 'former_name',
                        'abbreviation'
                    )
                    ORDER BY alias_confidence DESC, about_confidence DESC
                    LIMIT 64
                    """
                ).fetchall()
            except Exception:
                rows = []
        return [
            str(row["alias_text"]).strip() for row in rows if str(row["alias_text"] or "").strip()
        ]


def classify_transcript_change(
    fast_text: str,
    whisper_text: str,
    *,
    accepted_aliases: list[str] | None = None,
) -> str:
    surface_fast = [token.casefold() for token in _WORD.findall(fast_text)]
    surface_whisper = [token.casefold() for token in _WORD.findall(whisper_text)]
    if surface_fast == surface_whisper:
        return "surface"
    fast_tokens = surface_fast
    whisper_tokens = surface_whisper
    protected_fast = [token.casefold() for token in _PROTECTED.findall(fast_text)]
    protected_whisper = [token.casefold() for token in _PROTECTED.findall(whisper_text)]
    if protected_fast != protected_whisper:
        return "material"
    if _normalized_matches(_SPELLED_NUMBER, fast_text) != _normalized_matches(
        _SPELLED_NUMBER,
        whisper_text,
    ):
        return "material"
    if _normalized_matches(_UNIT, fast_text) != _normalized_matches(
        _UNIT,
        whisper_text,
    ):
        return "material"
    if _normalized_matches(_TEMPORAL, fast_text) != _normalized_matches(
        _TEMPORAL,
        whisper_text,
    ):
        return "material"
    if _matched_aliases(fast_text, accepted_aliases) != _matched_aliases(
        whisper_text,
        accepted_aliases,
    ):
        return "material"
    if _proper_name_tokens(fast_text) != _proper_name_tokens(whisper_text):
        return "material"
    distance = 1.0 - SequenceMatcher(None, fast_tokens, whisper_tokens).ratio()
    if distance > 0.15:
        return "material"
    return "lexical"


def _validate_transcript_decision(
    raw: dict[str, Any] | None,
    fast_text: str,
    whisper_text: str,
    *,
    fallback_class: str,
    accepted_aliases: list[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {
            "decision": "ask_user",
            "text": fast_text,
            "changeClass": fallback_class,
            "confidence": 0.0,
            "repairNeeded": False,
            "ambiguousSpans": [],
            "clarificationQuestion": (
                "I may have misheard that—could you repeat the part that changed?"
            ),
        }
    decision = str(raw.get("decision") or "ask_user")
    if decision not in {"keep_fast", "use_whisper", "corrected", "ask_user"}:
        decision = "ask_user"
    text = str(raw.get("text") or "").strip()
    if decision == "keep_fast":
        text = fast_text
    elif decision == "use_whisper":
        text = whisper_text
    confidence = _bounded_confidence(raw.get("confidence"))
    allowed_tokens = {
        token.casefold() for token in [*_WORD.findall(fast_text), *_WORD.findall(whisper_text)]
    }
    alias_tokens = {
        token.casefold() for alias in (accepted_aliases or []) for token in _WORD.findall(alias)
    }
    if decision == "corrected":
        introduced = {token.casefold() for token in _WORD.findall(text)} - allowed_tokens
        if not introduced.issubset(alias_tokens):
            decision = "ask_user"
            confidence = 0.0
    change_class = str(raw.get("changeClass") or fallback_class)
    if change_class not in {"surface", "lexical", "material"}:
        change_class = fallback_class
    if fallback_class == "material" or (
        decision == "corrected"
        and (
            classify_transcript_change(
                fast_text,
                text,
                accepted_aliases=accepted_aliases,
            )
            == "material"
            or classify_transcript_change(
                whisper_text,
                text,
                accepted_aliases=accepted_aliases,
            )
            == "material"
        )
    ):
        change_class = "material"
    clarification = str(raw.get("clarificationQuestion") or "").strip() or None
    if decision == "ask_user" and clarification is None:
        clarification = "I may have misheard that—could you repeat the part that changed?"
    repair_needed = (
        change_class == "material"
        and decision in {"use_whisper", "corrected"}
        and raw.get("repairNeeded") is True
    )
    return {
        "decision": decision,
        "text": text or fast_text,
        "changeClass": change_class,
        "confidence": confidence,
        "repairNeeded": repair_needed,
        "ambiguousSpans": (
            raw.get("ambiguousSpans") if isinstance(raw.get("ambiguousSpans"), list) else []
        ),
        "clarificationQuestion": clarification,
    }


def _json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    return value if isinstance(value, dict) else None


def _normalized_matches(pattern: re.Pattern[str], text: str) -> list[str]:
    return [str(match.group(0)).casefold().replace(".", "") for match in pattern.finditer(text)]


def _matched_aliases(
    text: str,
    aliases: list[str] | None,
) -> set[tuple[str, ...]]:
    text_tokens = tuple(token.casefold() for token in _WORD.findall(text))
    matches: set[tuple[str, ...]] = set()
    for alias in aliases or []:
        alias_tokens = tuple(token.casefold() for token in _WORD.findall(alias))
        if not alias_tokens or len(alias_tokens) > len(text_tokens):
            continue
        width = len(alias_tokens)
        if any(
            text_tokens[index : index + width] == alias_tokens
            for index in range(len(text_tokens) - width + 1)
        ):
            matches.add(alias_tokens)
    return matches


def _bounded_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(confidence):
        return 0.0
    return max(0.0, min(1.0, confidence))


def _proper_name_tokens(text: str) -> list[str]:
    tokens = re.findall(r"\b[A-Z][A-Za-z'-]+\b", text)
    return [token.casefold() for token in tokens if token not in {"I"} and len(token) > 1]
