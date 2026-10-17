from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class DeliveryPlanV3(BaseModel):
    """Maya's accepted, non-generative delivery-control surface."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[3] = 3
    stance: Literal[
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
    ] = "neutral"
    pace: Literal["slow", "measured", "natural", "brisk"] = "natural"
    energy: int = Field(default=2, ge=0, le=4)
    warmth: int = Field(default=2, ge=0, le=4)
    tension: int = Field(default=1, ge=0, le=4)
    pauses: Literal["light", "natural", "deliberate"] = "natural"


NEUTRAL_PLAN = DeliveryPlanV3()
MAX_QWEN_INSTRUCTION_CHARS = 500

_STANCE = {
    "neutral": "grounded and natural",
    "bright": "bright, alert, and lightly smiling",
    "playful": "playful and quick-witted without sounding performative",
    "dry": "understated, dry, and subtly amused",
    "warm": "warm, close, and emotionally present",
    "tender": "gentle and tender without becoming breathy",
    "concerned": "quietly concerned and attentive",
    "steady": "calm, steady, and reassuring",
    "firm": "firm, clear, and controlled",
    "raw": "quietly raw and unpolished",
    "subdued": "subdued and low-key while remaining intelligible",
    "uncertain": "genuinely tentative and thoughtful",
    "tired": "slightly tired and unvarnished while remaining clear",
}

_PACE = {
    "slow": "Use a slow pace",
    "measured": "Use a measured pace",
    "natural": "Use a natural conversational pace",
    "brisk": "Use a brisk conversational pace",
}

_PAUSES = {
    "light": "with light pauses",
    "natural": "with natural pauses",
    "deliberate": "with deliberate, meaningful pauses",
}

_ENERGY = (
    "very low energy",
    "low energy",
    "moderate energy",
    "lively energy",
    "high energy",
)

_WARMTH = (
    "emotionally cool",
    "restrained warmth",
    "balanced warmth",
    "clear warmth",
    "deep warmth",
)

_TENSION = (
    "fully relaxed",
    "relaxed",
    "slightly tense",
    "noticeably tense",
    "highly tense",
)


def normalize_delivery_plan(value: Any) -> tuple[DeliveryPlanV3, bool]:
    """Return a validated V3 plan and whether neutral fallback was required."""

    if value is None:
        return NEUTRAL_PLAN, False
    try:
        return DeliveryPlanV3.model_validate(value), False
    except (ValidationError, TypeError, ValueError):
        return NEUTRAL_PLAN, True


def instruction_for(plan: DeliveryPlanV3) -> str:
    """Compile V3 through a closed phrase table."""

    instruction = (
        "Speak only the supplied text in natural English with fixed Ryan voice. "
        f"Tone: {_STANCE[plan.stance]}. Pace: {plan.pace}; pauses: {plan.pauses}; "
        f"energy {plan.energy}/4, warmth {plan.warmth}/4, tension {plan.tension}/4. "
        "Diction: use the delivery parameters above. "
        "Preserve every word. Perform written fillers, "
        "repetitions, cutoffs, and stutters subtly; never say punctuation names "
        "or normalize them. Never add words, disfluencies, directions, or markup. "
        "Breaks and restarts are external."
    )
    if len(instruction) > MAX_QWEN_INSTRUCTION_CHARS:
        raise RuntimeError("closed Qwen instruction compiler exceeded its limit")
    return instruction


# Compatibility for code importing the prior name. Validation is V3.
DeliveryPlanV2 = DeliveryPlanV3
