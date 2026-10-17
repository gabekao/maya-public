from __future__ import annotations

import re
from typing import Any

BACKGROUND_REQUEST = re.compile(
    r"\b(in the background|background task|think about (?:it|this) and|"
    r"come back to (?:it|this)|work on (?:it|this) while|take your time)\b",
    re.IGNORECASE,
)
MAX_REASONING_REQUEST = re.compile(
    r"\b(think (?:very )?(?:carefully|deeply)|deep reasoning|rigorous(?:ly)?|"
    r"architecture|root cause|threat model|formal analysis|prove|debug|"
    r"multi[- ]step|trade[- ]offs?)\b",
    re.IGNORECASE,
)
ADAPTIVE_REASONING_REQUEST = re.compile(
    r"\b(analy[sz]e|evaluate|compare|decide|recommend|plan|strategy|review|"
    r"reason through|figure out|investigate|diagnose|why (?:does|did|is|are)|"
    r"identity|memory|prompt|schema|governance|consent|provenance|revision|"
    r"security|privacy|tool call|migration)\b",
    re.IGNORECASE,
)
LIGHT_TURN = re.compile(
    r"^\s*(hi|hey|hello|thanks|thank you|okay|ok|got it|sounds good|"
    r"yes|no|yep|nope|sure)[.!?\s]*$",
    re.IGNORECASE,
)
GLM_REQUIRED = re.compile(
    r"\b(identity|memory|memories|prompt|schema|governance|consent|provenance|"
    r"revision|runtime|app stack|stack|setting|configuration|config|voice|"
    r"history|tool|database|migration|security|privacy|credential|"
    r"inspect|review|validate|accept|reject|remember|forget|save|delete|"
    r"change|update|set|stage|implement|build|debug|diagnose|architecture|"
    r"root cause|threat model|legal|medical|financial)\b",
    re.IGNORECASE,
)
EXPLICIT_WEB_SEARCH_REQUEST = re.compile(
    r"\b(search (?:the )?web|web search|browse (?:the )?web|"
    r"look (?:it|this|that) up|look up|find (?:online )?sources?|"
    r"verify (?:online|on the web))\b",
    re.IGNORECASE,
)
FRESHNESS_SIGNAL = re.compile(
    r"\b(latest|newest|most recent|currently|today(?:'s)?|right now|current)\b",
    re.IGNORECASE,
)
FRESHNESS_SENSITIVE_SUBJECT = re.compile(
    r"\b(news|headlines?|current events?|weather|forecast|prices?|stocks?|"
    r"markets?|exchange rates?|scores?|standings|elections?|presidents?|"
    r"prime ministers?|governors?|mayors?|ceos?|rules?|laws?|regulations?|"
    r"versions?|releases?|software updates?|service (?:status|outages?)|"
    r"(?:sports?|games?|flights?|trains?|public events?|nba|nfl|nhl|mlb|"
    r"wnba|epl) schedules?|schedules? (?:for )?(?:sports?|games?|flights?|"
    r"trains?|public events?|nba|nfl|nhl|mlb|wnba|epl))\b",
    re.IGNORECASE,
)


def choose_turn_plan(
    message: str,
    response_shape: dict[str, Any],
) -> dict[str, Any]:
    """Route cognition locally without inserting another API call in the live path."""

    stripped = message.strip()
    reasons: list[str] = []
    background_recommended = bool(BACKGROUND_REQUEST.search(stripped))
    explicit_web_search = bool(EXPLICIT_WEB_SEARCH_REQUEST.search(stripped))
    freshness_dependent = bool(
        FRESHNESS_SIGNAL.search(stripped)
        and FRESHNESS_SENSITIVE_SUBJECT.search(stripped)
    )
    web_search_requested = explicit_web_search or freshness_dependent
    if background_recommended:
        reasons.append("explicit_background_request")

    if MAX_REASONING_REQUEST.search(stripped):
        cognitive_mode = "deliberate"
        thinking_type = "enabled"
        reasoning_effort = "max"
        reasons.append("explicit_deep_or_multi_step_reasoning")
    elif (
        ADAPTIVE_REASONING_REQUEST.search(stripped)
        or len(stripped) >= 900
        or stripped.count("?") >= 3
        or len([line for line in stripped.splitlines() if line.strip()]) >= 7
    ):
        cognitive_mode = "adaptive"
        thinking_type = "enabled"
        reasoning_effort = "high"
        reasons.append("semantic_or_structural_reasoning_signal")
    else:
        cognitive_mode = "direct"
        thinking_type = "disabled"
        reasoning_effort = None
        reasons.append(
            "light_conversational_turn"
            if LIGHT_TURN.match(stripped)
            else "ordinary_low_complexity_turn"
        )

    route_hint = (
        "glm_required"
        if (
            cognitive_mode != "direct"
            or GLM_REQUIRED.search(stripped)
            or web_search_requested
        )
        else "deepseek_candidate"
    )
    if web_search_requested:
        reasons.append("explicit_web_search_or_freshness_signal")
        reasons.append(
            "explicit_web_search_request"
            if explicit_web_search
            else "volatile_subject_with_freshness_signal"
        )
    elif route_hint == "glm_required" and cognitive_mode == "direct":
        reasons.append("identity_state_tool_or_high_stakes_boundary")

    return {
        "version": 1,
        "source": "deterministic_cascade_router_v1",
        "responseMode": response_shape["mode"],
        "responseTier": response_shape["tier"],
        "responseTurnKind": response_shape.get("turnKind", "continue"),
        "cognitiveMode": cognitive_mode,
        "thinkingType": thinking_type,
        "reasoningEffort": reasoning_effort,
        "routeHint": route_hint,
        "backgroundRecommended": background_recommended,
        "webSearchRequested": web_search_requested,
        "reasons": reasons,
        "invariants": {
            "toolsRequireGlm": True,
            "fastPathCanMutateState": False,
            "rawReasoningPersisted": True,
        },
    }


def reasoning_options(turn_plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": turn_plan["thinkingType"],
        "effort": turn_plan.get("reasoningEffort"),
    }
