from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

SUCCESSFUL_ACTION_STATUSES = frozenset(
    {
        "staged",
        "partially_staged",
        "reviewed",
        "closed",
        "deleted",
        "queued",
        "changed",
    }
)

ACTION_CLAIM_CORRECTION = (
    "That action was not completed; no matching successful tool receipt was produced."
)

_FAILURE_VALUES = frozenset(
    {
        "cancelled",
        "canceled",
        "denied",
        "error",
        "failed",
        "failure",
        "invalid",
        "not_staged",
        "rejected",
    }
)

_STATUS_BY_VALUE = {
    "staged": "staged",
    "partially_staged": "partially_staged",
    "reviewed": "reviewed",
    "closed": "closed",
    "deleted": "deleted",
    "queued": "queued",
    "changed": "changed",
}

_CLAIM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "staged": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|part(?:ly|ially)\s+|successfully\s+)*staged\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*(?:stage|staging)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) "
            r"(?:change|memory|proposal|revision|update))"
            r"\s+(?:has been|was|is|'s)\s+"
            r"(?:(?:part(?:ly|ially)|successfully)\s+)?staged\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:the\s+)?"
            r"(?:change|memory|proposal|revision|update)?\s*"
            r"(?:part(?:ly|ially)\s+)?staged\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:change|memory|proposal|revision|update)\s+"
            r"(?:successfully\s+)?staged\b",
            re.IGNORECASE,
        ),
    ),
    "saved": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*"
            r"(?:saved|stored|recorded|committed)\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:change|memory|memory item|prompt|proposal|revision|setting|update)"
            r"\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*"
            r"(?:save|saving|store|storing|record|recording|commit|committing)\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:change|memory|memory item|prompt|proposal|revision|setting|update)"
            r"\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) "
            r"(?:change|memory|proposal|revision|update))"
            r"\s+(?:has been|was|is|'s)\s+(?:successfully\s+)?"
            r"(?:saved|stored|recorded|committed)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'ve| have| just)?\s*|we(?:'ve| have| just)?\s*|"
            r"let me\s+|i(?:'ll| will|'m| am)\s+)"
            r"(?:locked|lock|locking)\s+(?:that|this|it|the memory)?\s*in\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) (?:change|memory|update))"
            r"(?:'s| is| was| has been)\s+locked\s+in\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:saved|stored|recorded|"
            r"committed|locked\s+in)\b",
            re.IGNORECASE,
        ),
    ),
    "reviewed": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*reviewed\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:backlog|memories|memory|memory backlog|memory item)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*(?:review|reviewing)\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:backlog|memories|memory|memory backlog|memory item)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) (?:memory|item|backlog))"
            r"\s+(?:has been|was|is|'s)\s+(?:successfully\s+)?reviewed\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:the\s+)?"
            r"(?:memory|item|backlog)?\s*reviewed\b",
            re.IGNORECASE,
        ),
    ),
    "deleted": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*"
            r"(?:deleted|removed|purged)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*"
            r"(?:delete|deleting|remove|removing|purge|purging)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) "
            r"(?:session|conversation|thread|item))"
            r"\s+(?:has been|was|is|'s)\s+(?:successfully\s+)?"
            r"(?:deleted|removed|purged)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:deleted|removed|purged)\b",
            re.IGNORECASE,
        ),
    ),
    "closed": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*closed\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*(?:close|closing)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) "
            r"(?:session|conversation|thread))"
            r"\s+(?:has been|was|is|'s)\s+(?:successfully\s+)?closed\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:the\s+)?"
            r"(?:session|conversation|thread)?\s*closed\b",
            re.IGNORECASE,
        ),
    ),
    "queued": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*"
            r"(?:queued|scheduled)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*"
            r"(?:queue|queuing|queueing|schedule|scheduling)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:it|this|that|(?:this|that|the) "
            r"(?:job|task|review|reflection))"
            r"\s+(?:has been|was|is|'s)\s+(?:successfully\s+)?"
            r"(?:queued|scheduled)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[.!?]\s+)(?:done[\s,:;—-]*)?(?:queued|scheduled)\b",
            re.IGNORECASE,
        ),
    ),
    "changed": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*(?:applied|changed|edited|modified|set|"
            r"updated)\s+(?:(?:the|this|that|my|our)\s+)?"
            r"(?:change|configuration|history|identity|main prompt|memory|preference|"
            r"prompt|retention|revision|setting|settings|update)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*(?:apply|applying|change|changing|"
            r"edit|editing|modify|modifying|set|setting|update|updating)\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:change|configuration|history|identity|main prompt|memory|preference|"
            r"prompt|retention|revision|setting|settings|update)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:(?:this|that|the)\s+)?(?:change|configuration|history|identity|"
            r"main prompt|memory|preference|prompt|retention|revision|setting|settings|"
            r"update)\s+(?:has been|was|is|'s)\s+(?:now\s+|successfully\s+)?"
            r"(?:applied|changed|edited|modified|set|updated)\b",
            re.IGNORECASE,
        ),
    ),
    "activated": (
        re.compile(
            r"\b(?:i(?:\s+have|'ve)?|we(?:\s+have|'ve)?)\s+"
            r"(?:just\s+|successfully\s+)*activated\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:identity|main prompt|memory|prompt|revision|setting|settings)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:i(?:'m| am)|we(?:'re| are)|let me|i(?:'ll| will))\s+"
            r"(?:go ahead and\s+|successfully\s+)*(?:activate|activating)\s+"
            r"(?:(?:the|this|that|my|our)\s+)?"
            r"(?:identity|main prompt|memory|prompt|revision|setting|settings)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:(?:this|that|the)\s+)?(?:identity|main prompt|memory|prompt|"
            r"revision|setting|settings)\s+(?:has been|was|is|'s)\s+"
            r"(?:now\s+)?(?:active|activated|live)\b",
            re.IGNORECASE,
        ),
    ),
}

_NEGATED_ACTION = re.compile(
    r"\b(?:did(?:\s+not|n't)|do(?:\s+not|n't)|have(?:\s+not|n't)|"
    r"has(?:\s+not|n't)|was(?:\s+not|n't)|is(?:\s+not|n't)|not|never|"
    r"without)\b[^.!?\n]{0,32}$",
    re.IGNORECASE,
)

_SENTENCE_BOUNDARY = re.compile(r"(?:[.!?](?:[\"'’”)\]]*)[ \t\r\n]+|[.!?](?:[\"'’”)\]]*)$)")

_EXPLICIT_OBJECT_ID = re.compile(
    r"\b(?:identity|mem|memory|mreview|prompt|reflection|revision|session)"
    r"_[A-Za-z0-9-]{8,}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    action_kind: str
    status: str
    summary: str
    object_refs: list[dict[str, str]]
    details: dict[str, Any]

    @property
    def successful(self) -> bool:
        return self.status in SUCCESSFUL_ACTION_STATUSES


@dataclass(frozen=True, slots=True)
class _BufferedSegment:
    text: str
    claim_kinds: frozenset[str]


def action_kind_for_tool(tool_name: str, arguments: Mapping[str, Any]) -> str:
    if tool_name == "maya_stage_change":
        requested_kind = str(arguments.get("kind") or "").strip()
        return requested_kind or "staged_change"
    return {
        "maya_review_memory": "memory_review",
        "maya_close_session": "session_close",
        "maya_delete_session": "session_delete",
        "maya_cleanup_empty_sessions": "session_cleanup",
        "maya_tune_temporal_attention": "technical_setting_change",
    }.get(tool_name, tool_name.removeprefix("maya_") or "tool_action")


def classify_action_outcome(
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    result: Any = None,
    error: str | None = None,
    error_details: Mapping[str, Any] | None = None,
) -> ActionOutcome:
    """Classify domain success separately from successful tool transport."""

    action_kind = action_kind_for_tool(tool_name, arguments)
    details = {
        "toolName": tool_name,
        "arguments": dict(arguments),
        "domainResult": result,
    }
    if error:
        details["error"] = error
        if error_details:
            details["errorDetails"] = dict(error_details)
        return ActionOutcome(
            action_kind=action_kind,
            status="failed",
            summary=f"{_action_label(action_kind)} failed.",
            object_refs=_object_refs({"arguments": arguments, "result": result}),
            details=details,
        )

    status = _classify_status(tool_name, result)
    return ActionOutcome(
        action_kind=action_kind,
        status=status,
        summary=_summary_for_status(action_kind, status),
        object_refs=_object_refs({"arguments": arguments, "result": result}),
        details=details,
    )


def action_claim_kinds(text: str) -> frozenset[str]:
    kinds: set[str] = set()
    for kind, patterns in _CLAIM_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(text)
            if match is None:
                continue
            if _NEGATED_ACTION.search(text[: match.start()]):
                continue
            kinds.add(kind)
            break
    return frozenset(kinds)


def receipt_supports_claim(
    claim_kind: str,
    claim_text: str,
    receipt: Mapping[str, Any],
) -> bool:
    status = str(receipt.get("status") or "").strip().lower()
    if status not in SUCCESSFUL_ACTION_STATUSES:
        return False
    if status == "partially_staged" and not re.search(
        r"\b(?:part(?:ly|ially)|some|one or more|\d+\s+(?:of|item))\b",
        claim_text,
        re.IGNORECASE,
    ):
        return False
    supported = {
        "staged": {"staged", "partially_staged"},
        "saved": set(),
        "reviewed": {"reviewed"},
        "deleted": {"deleted"},
        "closed": {"closed"},
        "queued": {"queued"},
        "changed": {"changed"},
        "activated": set(),
    }.get(claim_kind, set())
    if status not in supported:
        return False

    action_kind = str(receipt.get("actionKind") or receipt.get("action_kind") or "").strip()
    expected_action_kinds = _expected_action_kinds(claim_kind, claim_text)
    if expected_action_kinds and action_kind not in expected_action_kinds:
        return False

    explicit_ids = {value.lower() for value in _EXPLICIT_OBJECT_ID.findall(claim_text)}
    if explicit_ids:
        receipt_ids = _receipt_object_ids(receipt)
        if not explicit_ids.issubset(receipt_ids):
            return False
    return True


def claims_have_receipts(
    claim_kinds: Iterable[str],
    claim_text: str,
    receipts: Iterable[Mapping[str, Any]],
) -> bool:
    receipt_values = list(receipts)
    return all(
        any(receipt_supports_claim(claim_kind, claim_text, receipt) for receipt in receipt_values)
        for claim_kind in claim_kinds
    )


class ActionClaimGuard:
    """Buffers action-claim sentences until a matching receipt exists."""

    def __init__(self, correction: str = ACTION_CLAIM_CORRECTION):
        self.correction = correction
        self._fragment = ""
        self._blocked: list[_BufferedSegment] = []
        self._correction_emitted = False
        self._separator_due = False

    def feed(
        self,
        text: str,
        receipts: Iterable[Mapping[str, Any]] = (),
    ) -> list[str]:
        if not text:
            return []
        self._fragment += text
        complete, self._fragment = _take_complete_sentences(self._fragment)
        emitted: list[str] = []
        for segment in complete:
            emitted.extend(self._accept_segment(segment, receipts))
        return emitted

    def finish_round(
        self,
        receipts: Iterable[Mapping[str, Any]] = (),
    ) -> list[str]:
        emitted: list[str] = []
        if self._fragment:
            fragment = self._fragment
            self._fragment = ""
            emitted.extend(self._accept_segment(fragment, receipts))
        emitted.extend(self.release(receipts))
        return emitted

    def release(
        self,
        receipts: Iterable[Mapping[str, Any]],
        *,
        final: bool = False,
    ) -> list[str]:
        receipt_values = list(receipts)
        emitted: list[str] = []
        while self._blocked:
            segment = self._blocked[0]
            if segment.claim_kinds and claims_have_receipts(
                segment.claim_kinds,
                segment.text,
                receipt_values,
            ):
                emitted.append(self._with_separator(segment.text))
                self._blocked.pop(0)
                continue
            if segment.claim_kinds and final:
                if not self._correction_emitted:
                    emitted.append(self._with_separator(self.correction))
                    self._correction_emitted = True
                    self._separator_due = True
                self._blocked.pop(0)
                continue
            if segment.claim_kinds:
                break
            emitted.append(self._with_separator(segment.text))
            self._blocked.pop(0)
        return emitted

    def finalize(
        self,
        receipts: Iterable[Mapping[str, Any]] = (),
    ) -> list[str]:
        emitted = self.finish_round(receipts)
        emitted.extend(self.release(receipts, final=True))
        return emitted

    def _accept_segment(
        self,
        text: str,
        receipts: Iterable[Mapping[str, Any]],
    ) -> list[str]:
        claims = action_claim_kinds(text)
        if self._blocked or claims:
            self._blocked.append(_BufferedSegment(text, claims))
            return self.release(receipts)
        return [text]

    def _with_separator(self, text: str) -> str:
        if self._separator_due and text and not text[0].isspace():
            text = "\n\n" + text
        if text:
            self._separator_due = False
        return text


def _classify_status(tool_name: str, result: Any) -> str:
    if not isinstance(result, Mapping):
        return "failed"

    explicit_state = str(result.get("state") or "").strip().lower()
    explicit_status = str(result.get("status") or "").strip().lower()
    for value in (explicit_state, explicit_status):
        if value in _STATUS_BY_VALUE:
            return _STATUS_BY_VALUE[value]
        if value in _FAILURE_VALUES:
            return "failed"

    if tool_name == "maya_stage_change":
        return "failed"
    if tool_name == "maya_review_memory":
        return "reviewed" if result.get("reviewId") else "failed"
    if tool_name == "maya_close_session":
        return "closed" if result.get("closed") is True else "failed"
    if tool_name == "maya_delete_session":
        return "deleted" if result.get("deleted") is True else "failed"
    if tool_name == "maya_cleanup_empty_sessions":
        try:
            deleted_count = int(result.get("deletedCount") or 0)
        except (TypeError, ValueError):
            deleted_count = 0
        return "deleted" if deleted_count > 0 else "failed"

    if result.get("queued") is True:
        return "queued"
    if result.get("reviewId"):
        return "reviewed"
    if result.get("closed") is True:
        return "closed"
    if result.get("deleted") is True:
        return "deleted"
    if _contains_domain_failure(result):
        return "failed"
    return "failed"


def _contains_domain_failure(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = str(key).lower()
            if normalized_key in {"ok", "success", "succeeded"} and item is False:
                return True
            if (
                normalized_key in {"state", "status", "outcome"}
                and str(item).strip().lower() in _FAILURE_VALUES
            ):
                return True
            if _contains_domain_failure(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_domain_failure(item) for item in value)
    return False


def _expected_action_kinds(claim_kind: str, claim_text: str) -> set[str]:
    lowered = claim_text.lower()
    if re.search(r"\b(?:memory|memories|backlog)\b", lowered):
        if claim_kind == "reviewed":
            return {"memory_review"}
        if claim_kind in {"saved", "staged"}:
            return {
                "memory_create",
                "memory_create_batch",
                "memory_update",
                "memory_maintenance_batch",
            }
    if re.search(r"\b(?:identity|identity schema|personality)\b", lowered):
        return {"identity_patch"}
    if re.search(r"\b(?:main prompt|prompt)\b", lowered):
        return {"main_prompt_change"}
    if re.search(
        r"\b(?:configuration|preference|retention|setting|settings)\b",
        lowered,
    ):
        return {"retention_change", "technical_setting_change"}
    if re.search(r"\b(?:historical source|history)\b", lowered):
        return {"history_lifecycle_change"}
    if re.search(r"\b(?:reflection|reflection question)\b", lowered):
        return {"queue_reflection"}
    if re.search(r"\b(?:conversation|session|thread)\b", lowered):
        if claim_kind == "closed":
            return {"session_close"}
        if claim_kind == "deleted":
            return {"session_cleanup", "session_delete"}
    return set()


def _receipt_object_ids(receipt: Mapping[str, Any]) -> set[str]:
    raw_refs = receipt.get("objectRefs") or receipt.get("object_refs") or []
    values: set[str] = set()
    if isinstance(raw_refs, Mapping):
        raw_refs = [raw_refs]
    if not isinstance(raw_refs, (list, tuple)):
        return values
    for ref in raw_refs:
        value = ref.get("id") if isinstance(ref, Mapping) else ref
        if isinstance(value, (str, int)):
            values.add(str(value).lower())
    return values


def _object_refs(value: Any) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                key_text = str(key)
                if (
                    key_text.lower().endswith("id")
                    and isinstance(nested, (str, int))
                    and str(nested).strip()
                ):
                    ref = (key_text, str(nested))
                    if ref not in seen:
                        seen.add(ref)
                        refs.append({"kind": key_text, "id": str(nested)})
                else:
                    visit(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)

    visit(value)
    return refs[:50]


def _summary_for_status(action_kind: str, status: str) -> str:
    label = _action_label(action_kind)
    return {
        "staged": f"{label} staged.",
        "partially_staged": f"{label} partially staged.",
        "reviewed": f"{label} reviewed.",
        "closed": f"{label} closed.",
        "deleted": f"{label} deleted.",
        "queued": f"{label} queued.",
        "changed": f"{label} changed.",
        "failed": f"{label} failed.",
    }[status]


def _action_label(action_kind: str) -> str:
    return action_kind.replace("_", " ").strip().capitalize() or "Action"


def _take_complete_sentences(value: str) -> tuple[list[str], str]:
    segments: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(value):
        end = match.end()
        if end <= start:
            continue
        segments.append(value[start:end])
        start = end
    return segments, value[start:]
