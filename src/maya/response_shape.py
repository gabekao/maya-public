from __future__ import annotations

import re
from typing import Any

EXPLICIT_BREVITY_REQUEST = re.compile(
    r"(?:^\s*(?:please\s+)?(?:briefly|concisely|in one sentence|"
    r"short answer|quick answer|tl;?dr)\b|"
    r"\b(?:keep|make) (?:it|this|your answer) (?:brief|short|concise)\b|"
    r"\b(?:answer|explain|summari[sz]e|tell me) .{0,24}\b"
    r"(?:briefly|concisely)\b)",
    re.IGNORECASE,
)
EXPLICIT_ANALYSIS_REQUEST = re.compile(
    r"(?:^\s*(?:please\s+)?(?:analy[sz]e|evaluate|compare|diagnose|debug|"
    r"review|investigate|design|architect)\b|"
    r"\b(?:in depth|deep dive|detailed analysis|thorough analysis|"
    r"comprehensive analysis|step[- ]by[- ]step|walk me through|"
    r"compare and contrast|reason through|root cause|trade[- ]offs?)\b)",
    re.IGNORECASE,
)
EXPLICIT_TASK_REQUEST = re.compile(
    r"(?:^\s*(?:please\s+)?(?:implement|build|change|update|stage|inspect|"
    r"check|search|browse|draft|create|delete|remove|fix|run|open|show)\b|"
    r"\b(?:just|let(?:'|’)s) (?:implement|build|change|update|stage|inspect|"
    r"check|search|browse|draft|create|delete|remove|fix|run|open|show)\b|"
    r"\b(?:can|could|would|will) you (?:please )?(?:implement|build|change|"
    r"update|stage|inspect|check|search|browse|draft|create|delete|remove|"
    r"fix|run|open|show)\b|"
    r"\b(?:go ahead|do it|do that|make the change|ship it)\b)",
    re.IGNORECASE,
)

# Retained only for fast-path routing compatibility and diagnostics. Ordinary
# conversation does not receive this number in its model-facing steering block.
MAXIMUM_WORDS = {
    "spoken": {
        "conversation": 160,
        "task": 300,
        "analysis": 650,
    },
    "text": {
        "conversation": 300,
        "task": 600,
        "analysis": 1200,
    },
}


def choose_response_shape(message: str, mode: str = "text") -> dict[str, Any]:
    """Separate ordinary conversation from turns that genuinely need a plan."""

    normalized_mode = "spoken" if mode == "spoken" else "text"
    stripped = message.strip()
    reasons: list[str] = []

    if EXPLICIT_TASK_REQUEST.search(stripped):
        turn_kind = "task"
        reasons.append("explicit_task_request")
    elif EXPLICIT_ANALYSIS_REQUEST.search(stripped):
        turn_kind = "analysis"
        reasons.append("explicit_analysis_request")
    else:
        turn_kind = "conversation"
        reasons.append("ordinary_conversation_without_response_outline")

    explicit_brevity = bool(EXPLICIT_BREVITY_REQUEST.search(stripped))
    if explicit_brevity:
        reasons.append("explicit_brevity_request")

    tier = (
        "deep"
        if turn_kind == "analysis" and not explicit_brevity
        else "brief"
        if explicit_brevity
        else "conversational"
    )
    maximum_words = MAXIMUM_WORDS[normalized_mode][turn_kind]
    if explicit_brevity:
        maximum_words = 55 if normalized_mode == "spoken" else 90

    return {
        "version": 3,
        "source": "deterministic_conversation_or_work_v3",
        "mode": normalized_mode,
        "tier": tier,
        "turnKind": turn_kind,
        "targetMaximumWords": maximum_words,
        "reasons": reasons,
        "instruction": (
            "Ordinary conversation has no response outline or numeric target."
            if turn_kind == "conversation"
            else (
                "Complete the requested task and report the material outcome "
                "without narrating routine steps."
                if turn_kind == "task"
                else "Develop the explicitly requested analysis to the depth it needs."
            )
        ),
    }


def response_shape_for_tier(
    mode: str,
    tier: str,
    *,
    reasons: list[str],
) -> dict[str, Any]:
    """Compatibility helper for runtime-authored turns with a fixed tier."""

    normalized_mode = "spoken" if mode == "spoken" else "text"
    turn_kind = "analysis" if tier == "deep" else "conversation"
    maximum_words = MAXIMUM_WORDS[normalized_mode][turn_kind]
    if tier == "brief":
        maximum_words = 55 if normalized_mode == "spoken" else 90
    return {
        "version": 3,
        "source": "deterministic_conversation_or_work_v3",
        "mode": normalized_mode,
        "tier": (
            tier if tier in {"brief", "conversational", "deep"} else "conversational"
        ),
        "turnKind": turn_kind,
        "targetMaximumWords": maximum_words,
        "reasons": reasons,
        "instruction": (
            "Ordinary conversation has no response outline or numeric target."
            if turn_kind == "conversation"
            else "Develop the explicitly requested analysis to the depth it needs."
        ),
    }
