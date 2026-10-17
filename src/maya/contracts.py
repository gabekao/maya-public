from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class ToolInputError(ValueError):
    """A repairable tool-input failure with model-readable correction details."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_tool_input",
        path: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.path = path
        self.details = dict(details or {})
        self.retryable = retryable

    def as_tool_error(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "code": self.code,
            "message": str(self),
            "retryable": self.retryable,
        }
        if self.path:
            result["path"] = self.path
        if self.details:
            result["details"] = self.details
        return result


class ProviderEvent(BaseModel):
    type: Literal[
        "text_delta",
        "complete",
        "error",
        "tool_call",
        "tool_status",
        "reasoning_delta",
        "reasoning_status",
        "usage",
        "web_search_results",
    ]
    data: dict[str, Any] = Field(default_factory=dict)


class BrainProvider(Protocol):
    @property
    def configured(self) -> bool: ...

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning: dict[str, Any] | None = None,
        web_search: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ): ...

    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema_hint: dict[str, Any] | None = None,
        usage_context: dict[str, Any] | None = None,
        reasoning: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        stream_response: bool = False,
    ) -> dict[str, Any]: ...


class SpeechRecognizer(Protocol):
    @property
    def configured(self) -> bool: ...

    async def transcribe_stream(self, audio_stream): ...


class SpeechSynthesizer(Protocol):
    @property
    def configured(self) -> bool: ...

    async def synthesize(self, text: str, voice_profile: dict[str, Any]): ...


class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]
    data_scope: list[str] = Field(default_factory=list)
    side_effect: bool = False
    confirmation: Literal["none", "session", "per_call"] = "per_call"
    timeout_seconds: int = 30
    enabled: bool = False


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1)


class SessionStartRequest(BaseModel):
    continued_from_session_id: str | None = None
    conversation_brain: Literal["deepseek", "glm"] = "deepseek"


class ConversationBrainUpdateRequest(BaseModel):
    conversation_brain: Literal["deepseek", "glm"]


class TranscriptEditRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20_000)
    base_revision_id: str = Field(alias="baseRevisionId", min_length=1)


class TemporalPresenceRequest(BaseModel):
    active: bool = True
    after_ordinal: int = Field(default=-1, ge=-1)


class SessionDeleteRequest(BaseModel):
    confirm_session_id: str = Field(min_length=1)


class RevisionRequest(BaseModel):
    session_id: str
    kind: Literal[
        "identity_patch",
        "memory_create",
        "memory_update",
        "memory_maintenance_batch",
        "retention_change",
        "main_prompt_change",
        "technical_setting_change",
        "history_lifecycle_change",
    ]
    patch: list[dict[str, Any]]
    rationale: str = Field(min_length=1)
    source_refs: list[str] = Field(default_factory=list)


class BehavioralExampleRequest(BaseModel):
    kind: Literal["sft", "preference"]
    messages: list[dict[str, str]]
    rejected_response: str | None = None
    labels: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(min_length=1)
    consent_scopes: list[str] = Field(default_factory=lambda: ["behavioral_dataset"])


class MemoryCreateRequest(BaseModel):
    kind: str = "episodic"
    subject: str = "maya"
    content: str = Field(min_length=1)
    importance: str = "normal"
    confidence: float = Field(default=0.5, ge=0, le=1)
    confidence_basis: str = "maya_inference"
    source_refs: list[str] = Field(min_length=1)
    consent_scopes: list[str] = Field(
        default_factory=lambda: [
            "store",
            "retrieve",
            "external_prompt",
            "self_revision_evidence",
        ]
    )


class MemoryReviewRequest(BaseModel):
    review_state: Literal[
        "unreviewed",
        "unsure",
        "accepted",
        "disputed",
        "rejected",
    ]
    rationale: str = Field(min_length=3, max_length=2000)
    memory_version_id: str = Field(min_length=1)


class MemoryGraphEdgeCandidateRequest(BaseModel):
    source_node_id: str = Field(min_length=1, max_length=200)
    target_node_id: str = Field(min_length=1, max_length=200)
    relation_type: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[a-z][a-z0-9_.-]*$",
    )
    rationale: str = Field(min_length=3, max_length=2000)
    confidence: float = Field(ge=0, le=1)
    source_refs: list[str] = Field(min_length=2, max_length=2)


class MemoryGraphEdgeReviewRequest(BaseModel):
    review_state: Literal["accepted", "disputed", "rejected"]
    rationale: str = Field(min_length=3, max_length=2000)
    edge_version_id: str = Field(min_length=1, max_length=200)


class BackgroundRunRequest(BaseModel):
    kind: Literal[
        "all",
        "memory_review",
        "reflection",
        "corpus_hygiene",
    ] = "all"


class ReflectionQueueRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    rationale: str = Field(default="", max_length=2000)
    source_refs: list[str] = Field(default_factory=list)
    priority: int = Field(default=0, ge=-10, le=10)


class MeditationDecisionRequest(BaseModel):
    decision: Literal["approve", "reject", "rollback", "reconsider"]
    rationale: str = Field(default="", max_length=2000)


class MeditationRunRequest(BaseModel):
    mode: Literal["full"] = "full"


class MemoryPurgeRequest(BaseModel):
    confirm_memory_id: str = Field(min_length=1)


class MemoryTrashPurgeRequest(BaseModel):
    confirmation: Literal["PURGE ALL TRASHED MEMORIES"]


class MainPromptUpdateRequest(BaseModel):
    content: str = Field(min_length=40, max_length=12_000)
    rationale: str = Field(min_length=3, max_length=2000)


class SpeechSynthesisRequest(BaseModel):
    session_id: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
