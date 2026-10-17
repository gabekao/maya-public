export const GEMMA_INPUT_MODES = [
  "stable_text",
  "audio_preview",
  "endpoint_audio",
] as const;

export type GemmaInputMode = (typeof GEMMA_INPUT_MODES)[number];

export type VoicePathStageState = "pending" | "active" | "done" | "error";

export type VoicePathStage = {
  id: string;
  label: string;
  state: VoicePathStageState;
  elapsedMs: number | null;
  detail: string | null;
};

export type VoicePathLane = {
  id: "input" | "gemma" | "deepseek" | "qwen";
  label: string;
  stages: VoicePathStage[];
};

export type GemmaRuntimeMetadata = {
  state: string;
  preambleEnabled: boolean;
  model: string;
  revision: string | null;
  inputModes: GemmaInputMode[];
  defaultInputMode: GemmaInputMode;
};

export type AuthoritativeAuthorMetadata = {
  provider: "deepseek";
  model: string;
};

export type VoiceRuntimeMetadata = {
  gemma: GemmaRuntimeMetadata;
  authoritativeAuthor: AuthoritativeAuthorMetadata;
};

type VoicePathStageId =
  | "input.live"
  | "input.gemma"
  | "input.endpoint"
  | "gemma.request"
  | "gemma.first_text"
  | "gemma.clause"
  | "gemma.validation"
  | "gemma.played"
  | "deepseek.request"
  | "deepseek.first_text"
  | "deepseek.header"
  | "deepseek.clause"
  | "deepseek.complete"
  | "qwen.preamble"
  | "qwen.answer"
  | "qwen.playback";

export type VoicePathState = {
  inputMode: GemmaInputMode;
  gemmaPreambleEnabled: boolean;
  deepseekSpeculationAdopted: boolean | null;
  qwenSpeculativePcmReused: boolean | null;
  detail: string;
  stages: Record<VoicePathStageId, VoicePathStage>;
};

export type VoicePathAction =
  | { type: "reset"; inputMode?: GemmaInputMode }
  | { type: "input_mode"; inputMode: GemmaInputMode }
  | { type: "gemma_runtime"; enabled: boolean }
  | { type: "server_event"; event: Record<string, unknown> };

const GEMMA_STAGE_IDS: VoicePathStageId[] = [
  "gemma.request",
  "gemma.first_text",
  "gemma.clause",
  "gemma.validation",
  "gemma.played",
];

const DEEPSEEK_STAGE_IDS: VoicePathStageId[] = [
  "deepseek.request",
  "deepseek.first_text",
  "deepseek.header",
  "deepseek.clause",
  "deepseek.complete",
];

export function initialVoicePathState(
  inputMode: GemmaInputMode = "stable_text",
  gemmaPreambleEnabled = false,
): VoicePathState {
  const stage = (
    id: VoicePathStageId,
    label: string,
  ): VoicePathStage => ({
    id,
    label,
    state: "pending",
    elapsedMs: null,
    detail: null,
  });
  return {
    inputMode,
    gemmaPreambleEnabled,
    deepseekSpeculationAdopted: null,
    qwenSpeculativePcmReused: null,
    detail: gemmaPreambleEnabled
      ? `Waiting for ${gemmaInputModeLabel(inputMode).toLocaleLowerCase()}`
      : "Waiting for speech",
    stages: {
      "input.live": stage("input.live", "Live speech"),
      "input.gemma": stage("input.gemma", gemmaInputModeLabel(inputMode)),
      "input.endpoint": stage("input.endpoint", "Whisper + Gemma perception"),
      "gemma.request": stage("gemma.request", "Request"),
      "gemma.first_text": stage("gemma.first_text", "First text"),
      "gemma.clause": stage("gemma.clause", "Clause"),
      "gemma.validation": stage("gemma.validation", "Endpoint check"),
      "gemma.played": stage("gemma.played", "Played"),
      "deepseek.request": stage("deepseek.request", "Request"),
      "deepseek.first_text": stage("deepseek.first_text", "First text"),
      "deepseek.header": stage("deepseek.header", "Delivery header"),
      "deepseek.clause": stage("deepseek.clause", "First clause"),
      "deepseek.complete": stage("deepseek.complete", "Complete"),
      "qwen.preamble": stage("qwen.preamble", "Preamble PCM"),
      "qwen.answer": stage("qwen.answer", "Answer PCM"),
      "qwen.playback": stage("qwen.playback", "Playback"),
    },
  };
}

export function reduceVoicePath(
  state: VoicePathState,
  action: VoicePathAction,
): VoicePathState {
  if (action.type === "reset") {
    return initialVoicePathState(
      action.inputMode ?? state.inputMode,
      state.gemmaPreambleEnabled,
    );
  }
  if (action.type === "input_mode") {
    if (state.inputMode === action.inputMode) return state;
    const next = initialVoicePathState(
      action.inputMode,
      state.gemmaPreambleEnabled,
    );
    return next;
  }
  if (action.type === "gemma_runtime") {
    if (state.gemmaPreambleEnabled === action.enabled) return state;
    return initialVoicePathState(state.inputMode, action.enabled);
  }

  const event = flattenEvent(action.event);
  const kind = eventKind(event);
  if (!kind) return state;
  const elapsedMs = eventElapsedMs(event);
  const reason =
    stringField(event, "reason", "code", "failureReason", "failure_reason") ??
    null;

  if (
    kindIs(
      kind,
      "speech.start",
      "speech.started",
      "input.speech.start",
      "input.speech.started",
      "user.speech.start",
    )
  ) {
    const next = initialVoicePathState(
      state.inputMode,
      state.gemmaPreambleEnabled,
    );
    return updateStage(next, "input.live", "active", elapsedMs, null, "Speech detected");
  }

  if (
    kindIs(
      kind,
      "transcript.reset",
      "user.transcript.reset",
      "input.transcript.reset",
    )
  ) {
    const next = initialVoicePathState(
      state.inputMode,
      state.gemmaPreambleEnabled,
    );
    return updateStage(
      next,
      "input.live",
      "active",
      elapsedMs,
      null,
      "Live input reset",
    );
  }

  if (
    kindIs(
      kind,
      "transcript.stable",
      "user.transcript.stable",
      "input.transcript.stable",
    )
  ) {
    let next = updateStage(
      state,
      "input.live",
      "active",
      elapsedMs,
      null,
      "Stable transcript text available",
    );
    if (state.gemmaPreambleEnabled && state.inputMode === "stable_text") {
      next = updateStage(
        next,
        "input.gemma",
        "done",
        elapsedMs,
        null,
        "Stable text available to Gemma",
      );
    }
    return next;
  }

  if (
    kindIs(
      kind,
      "speech.end",
      "speech.ended",
      "input.speech.end",
      "input.speech.ended",
      "user.speech.end",
    )
  ) {
    let next = updateStage(state, "input.live", "done", elapsedMs);
    if (state.gemmaPreambleEnabled) {
      next = updateStage(next, "input.gemma", "done", elapsedMs);
    }
    return updateStage(
      next,
      "input.endpoint",
      "active",
      elapsedMs,
      "Whisper transcribing; Gemma perceiving delivery",
      "Whisper transcribing; Gemma perceiving delivery",
    );
  }

  if (
    kindIs(
      kind,
      "transcript.primary.started",
      "input.transcript.primary.started",
    )
  ) {
    const recognizer = transcriptRecognizerLabel(event, "GPU Faster Whisper");
    const detail = `${recognizer} transcribing`;
    const next = updateStage(
      state,
      "input.endpoint",
      "active",
      elapsedMs,
      detail,
    );
    return withDetail(next, timingDetail(detail, elapsedMs));
  }

  if (
    kindIs(
      kind,
      "transcript.no.speech",
      "input.transcript.no.speech",
      "user.transcript.no.speech",
    )
  ) {
    const next = initialVoicePathState(
      state.inputMode,
      state.gemmaPreambleEnabled,
    );
    return withDetail(
      next,
      timingDetail("No speech detected · still listening", elapsedMs),
    );
  }

  if (
    kindIs(
      kind,
      "transcript.final",
      "user.transcript.final",
      "input.transcript.final",
      "transcript.completed",
    )
  ) {
    let next = updateStage(state, "input.live", "done");
    if (state.gemmaPreambleEnabled) {
      next = updateStage(next, "input.gemma", "done");
    }
    const recognizer = transcriptRecognizerLabel(event, "Endpoint recognizer");
    const fallbackReason = stringField(
      event,
      "fallbackReason",
      "fallback_reason",
    );
    const stageDetail = `${recognizer} final transcript${
      fallbackReason
        ? ` · ${reasonLabel(normalizeReason(fallbackReason))}`
        : ""
    }`;
    next = updateStage(
      next,
      "input.endpoint",
      "done",
      elapsedMs,
      stageDetail,
    );
    return withDetail(
      next,
      timingDetail(`${recognizer} transcript ready`, elapsedMs),
    );
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.requested",
      "assistant.preamble.started",
      "gemma.requested",
      "gemma.started",
      "assistant.bridge.requested",
    )
  ) {
    let next = updateStage(state, "input.gemma", "done", elapsedMs);
    next = updateStage(next, "gemma.request", "active", elapsedMs);
    return withDetail(next, timingDetail("Gemma preamble requested", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.first.text",
      "assistant.preamble.first.token",
      "gemma.first.text",
      "gemma.first.token",
      "gemma.text.delta",
    )
  ) {
    const isFirstText =
      state.stages["gemma.first_text"].elapsedMs === null;
    let next = updateStage(state, "gemma.request", "done");
    next = updateStage(
      next,
      "gemma.first_text",
      "done",
      isFirstText ? elapsedMs : undefined,
    );
    next = updateStage(next, "gemma.clause", "active");
    return isFirstText
      ? withDetail(next, timingDetail("Gemma produced first text", elapsedMs))
      : next;
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.clause.ready",
      "gemma.clause.ready",
      "assistant.bridge.prepared",
    )
  ) {
    let next = completeGemmaThrough(state, "gemma.clause", elapsedMs);
    next = updateStage(next, "qwen.preamble", "active");
    return withDetail(next, timingDetail("Gemma preamble clause ready", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.audio.started",
      "gemma.audio.started",
      "assistant.preamble.qwen.started",
      "gemma.qwen.started",
    )
  ) {
    const next = updateStage(state, "qwen.preamble", "active", elapsedMs);
    return withDetail(next, timingDetail("Qwen began preamble synthesis", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.audio.ready",
      "gemma.audio.ready",
      "assistant.preamble.qwen.ready",
      "gemma.qwen.ready",
      "assistant.bridge.audio.ready",
    )
  ) {
    let next = completeGemmaThrough(state, "gemma.clause");
    next = updateStage(next, "qwen.preamble", "done", elapsedMs);
    next = updateStage(next, "gemma.validation", "active");
    return withDetail(next, timingDetail("Preamble PCM ready", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.validated",
      "assistant.preamble.endpoint.validated",
      "gemma.validated",
      "gemma.endpoint.validated",
    )
  ) {
    if (event.accepted === false) {
      const failureReason = reason ?? "endpoint_validation_failed";
      const next = failStage(
        state,
        "gemma.validation",
        elapsedMs,
        failureReason,
      );
      return withDetail(
        next,
        `${preambleFailureLabel(failureReason)}${formatTimingSuffix(elapsedMs)}`,
      );
    }
    let next = updateStage(state, "gemma.validation", "done", elapsedMs);
    next = updateStage(next, "gemma.played", "active");
    return withDetail(next, timingDetail("Preamble passed endpoint validation", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.played",
      "gemma.played",
      "assistant.preamble.committed",
      "assistant.bridge.committed",
    )
  ) {
    let next = completeGemmaThrough(state, "gemma.played", elapsedMs);
    next = updateStage(next, "qwen.playback", "active", elapsedMs);
    return withDetail(next, timingDetail("Gemma preamble reached playback", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.handoff",
      "gemma.handoff",
    )
  ) {
    let next = updateStage(state, "gemma.played", "done", elapsedMs);
    next = updateStage(next, "qwen.playback", "done", elapsedMs);
    return withDetail(next, timingDetail("Handed off to DeepSeek", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.completed",
      "gemma.completed",
    )
  ) {
    let next = updateStage(state, "gemma.request", "done");
    next = updateStage(
      next,
      "gemma.first_text",
      "done",
      next.stages["gemma.first_text"].elapsedMs === null
        ? elapsedMs
        : undefined,
    );
    if ((numberField(event, "clauseCount", "clause_count") ?? 0) > 0) {
      next = updateStage(next, "gemma.clause", "done");
    }
    return withDetail(next, timingDetail("Gemma preamble authoring complete", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.preamble.discarded",
      "assistant.preamble.dropped",
      "assistant.preamble.cancelled",
      "assistant.preamble.canceled",
      "assistant.preamble.failed",
      "assistant.preamble.audio.failed",
      "assistant.preamble.qwen.failed",
      "gemma.discarded",
      "gemma.dropped",
      "gemma.cancelled",
      "gemma.canceled",
      "gemma.failed",
      "gemma.error",
      "assistant.bridge.discarded",
      "assistant.bridge.dropped",
    )
  ) {
    const failedStage = preambleFailureStage(reason, state);
    const next = failStage(state, failedStage, elapsedMs, reason);
    return withDetail(
      next,
      `${preambleFailureLabel(reason)}${formatTimingSuffix(elapsedMs)}`,
    );
  }

  if (
    kindIs(
      kind,
      "assistant.answer.requested",
      "assistant.answer.started",
      "deepseek.requested",
      "deepseek.started",
      "assistant.response.start",
      "response.start",
      "response.started",
    )
  ) {
    const eventSpeculationAdopted = booleanField(
      event,
      "speculationAdopted",
      "speculation_adopted",
    );
    const speculationAdopted =
      eventSpeculationAdopted ?? state.deepseekSpeculationAdopted;
    let next = updateStage(
      state,
      "deepseek.request",
      "active",
      elapsedMs,
      speculationAdopted === true ? "Pre-endpoint work adopted" : null,
    );
    if (eventSpeculationAdopted !== undefined) {
      next = {
        ...next,
        deepseekSpeculationAdopted: eventSpeculationAdopted,
      };
    }
    return withDetail(
      next,
      timingDetail(
        speculationAdopted === true
          ? "DeepSeek early start adopted"
          : "DeepSeek final answer requested",
        elapsedMs,
      ),
    );
  }

  if (
    kindIs(
      kind,
      "assistant.answer.first.text",
      "assistant.answer.first.token",
      "deepseek.first.text",
      "deepseek.first.token",
    )
  ) {
    let next = updateStage(state, "deepseek.request", "done");
    next = updateStage(next, "deepseek.first_text", "done", elapsedMs);
    next = updateStage(next, "deepseek.clause", "active");
    return withDetail(next, timingDetail("DeepSeek produced first text", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.answer.header.valid",
      "deepseek.header.valid",
      "assistant.answer.delivery.valid",
      "assistant.answer.delivery.rescue.applied",
    )
  ) {
    const source =
      stringField(event, "deliveryPlanSource", "delivery_plan_source", "source") ??
      "deepseek";
    const sourceLabel = deliverySourceLabel(source);
    const next = updateStage(
      state,
      "deepseek.header",
      "done",
      elapsedMs,
      `${sourceLabel} delivery`,
    );
    return withDetail(
      next,
      timingDetail(`${sourceLabel} delivery plan accepted`, elapsedMs),
    );
  }

  if (
    kindIs(
      kind,
      "assistant.answer.header.fallback",
      "deepseek.header.fallback",
      "assistant.answer.delivery.fallback",
    )
  ) {
    const source =
      stringField(event, "deliveryPlanSource", "delivery_plan_source", "source") ??
      "fallback";
    const next = updateStage(
      state,
      "deepseek.header",
      "done",
      elapsedMs,
      deliverySourceLabel(source),
    );
    return withDetail(
      next,
      `${deliverySourceLabel(source)} delivery plan${formatTimingSuffix(elapsedMs)}`,
    );
  }

  if (
    kindIs(
      kind,
      "assistant.answer.clause.ready",
      "deepseek.clause.ready",
    )
  ) {
    let next = updateStage(state, "deepseek.request", "done");
    next = updateStage(next, "deepseek.first_text", "done");
    next = updateStage(next, "deepseek.clause", "done", elapsedMs);
    next = updateStage(next, "qwen.answer", "active");
    return withDetail(next, timingDetail("DeepSeek first clause ready", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.answer.audio.started",
      "deepseek.audio.started",
      "assistant.answer.qwen.started",
      "deepseek.qwen.started",
    )
  ) {
    const next = updateStage(state, "qwen.answer", "active", elapsedMs);
    return withDetail(next, timingDetail("Qwen began final-answer synthesis", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.answer.audio.ready",
      "deepseek.audio.ready",
      "assistant.answer.qwen.ready",
      "deepseek.qwen.ready",
    )
  ) {
    let next = updateStage(state, "qwen.answer", "done", elapsedMs);
    next = updateStage(next, "qwen.playback", "active");
    return withDetail(next, timingDetail("Final-answer PCM ready", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.answer.completed",
      "deepseek.completed",
      "response.completed",
      "response.complete",
      "assistant.completed",
    )
  ) {
    let next = completeDeepSeekThrough(state, "deepseek.complete", elapsedMs);
    if (next.stages["qwen.answer"].state === "active") {
      next = updateStage(next, "qwen.answer", "done");
    }
    return withDetail(next, timingDetail("DeepSeek final answer complete", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "assistant.answer.failed",
      "assistant.answer.audio.failed",
      "assistant.answer.qwen.failed",
      "deepseek.failed",
      "deepseek.error",
      "response.error",
    )
  ) {
    const failedStage = answerFailureStage(reason);
    const next = failStage(state, failedStage, elapsedMs, reason);
    return withDetail(
      next,
      `${answerFailureLabel(reason)}${formatTimingSuffix(elapsedMs)}`,
    );
  }

  if (
    kindIs(
      kind,
      "assistant.text.delta",
      "assistant.delta",
      "response.text.delta",
      "response.delta",
    )
  ) {
    let next = updateStage(state, "deepseek.request", "done");
    if (next.stages["deepseek.first_text"].state === "pending") {
      next = updateStage(next, "deepseek.first_text", "done", elapsedMs);
      next = updateStage(next, "deepseek.clause", "active");
    }
    return next;
  }

  if (
    kindIs(
      kind,
      "audio.start",
      "audio.started",
      "response.audio.start",
      "response.audio.started",
    )
  ) {
    const role = eventAuthorityRole(event);
    const target =
      role === "non_authoritative_preamble" ? "qwen.preamble" : "qwen.answer";
    const eventSpeculativePcmReused =
      role === "authoritative_answer"
        ? booleanField(
            event,
            "speculativePcmReused",
            "speculative_pcm_reused",
          )
        : undefined;
    const speculativePcmReused =
      state.qwenSpeculativePcmReused === true ||
      eventSpeculativePcmReused === true
        ? true
        : eventSpeculativePcmReused ?? state.qwenSpeculativePcmReused;
    const reusedAnswerPcm =
      role === "authoritative_answer" && speculativePcmReused === true;
    let next = updateStage(
      state,
      target,
      "active",
      elapsedMs,
      reusedAnswerPcm
        ? "Pre-endpoint speculative PCM reused"
        : undefined,
    );
    if (eventSpeculativePcmReused !== undefined) {
      next = {
        ...next,
        qwenSpeculativePcmReused: speculativePcmReused,
      };
    }
    next = updateStage(next, "qwen.playback", "active", elapsedMs);
    return reusedAnswerPcm
      ? withDetail(next, timingDetail("Qwen speculative PCM reused", elapsedMs))
      : next;
  }

  if (
    kindIs(
      kind,
      "audio.done",
      "audio.end",
      "audio.ended",
      "response.audio.done",
    )
  ) {
    const role = eventAuthorityRole(event);
    const target =
      role === "non_authoritative_preamble" ? "qwen.preamble" : "qwen.answer";
    return updateStage(state, target, "done", elapsedMs);
  }

  if (
    kindIs(
      kind,
      "audio.playback.completed",
      "playback.completed",
    )
  ) {
    const next = updateStage(
      state,
      "qwen.playback",
      "done",
      elapsedMs,
      "Playback completed",
    );
    return withDetail(next, timingDetail("Playback completed", elapsedMs));
  }

  if (
    kindIs(
      kind,
      "audio.playback.interrupted",
      "playback.interrupted",
    )
  ) {
    const next = failStage(
      state,
      "qwen.playback",
      elapsedMs,
      reason ?? "playback_interrupted",
    );
    return withDetail(
      next,
      `Playback interrupted · ${reasonLabel(
        normalizeReason(reason ?? "playback_interrupted"),
      )}${formatTimingSuffix(elapsedMs)}`,
    );
  }

  if (
    kindIs(
      kind,
      "response.cancelled",
      "response.canceled",
      "assistant.answer.cancelled",
      "assistant.answer.canceled",
    )
  ) {
    const failedStage = activeResponseStage(state);
    const next = failStage(
      state,
      failedStage,
      elapsedMs,
      reason ?? "response_cancelled",
    );
    return withDetail(
      next,
      `Response cancelled · ${reasonLabel(
        normalizeReason(reason ?? "response_cancelled"),
      )}${formatTimingSuffix(elapsedMs)}`,
    );
  }

  if (
    kindIs(
      kind,
      "playback.failed",
      "audio.playback.failed",
      "assistant.playback.failed",
    )
  ) {
    const next = failStage(state, "qwen.playback", elapsedMs, reason);
    return withDetail(
      next,
      `${answerFailureLabel(reason ?? "playback_failure")}${formatTimingSuffix(elapsedMs)}`,
    );
  }

  return state;
}

export function voicePathReducer(
  state: VoicePathState,
  action: VoicePathAction,
): VoicePathState {
  return reduceVoicePath(state, action);
}

export function voicePathLanes(state: VoicePathState): VoicePathLane[] {
  const deepseekStages = DEEPSEEK_STAGE_IDS.map((id) => {
    const stage = state.stages[id];
    return id === "deepseek.request" &&
      state.deepseekSpeculationAdopted === true
      ? { ...stage, label: "Early start adopted" }
      : stage;
  });
  const qwenAnswer =
    state.qwenSpeculativePcmReused === true
      ? { ...state.stages["qwen.answer"], label: "Reused answer PCM" }
      : state.stages["qwen.answer"];
  const lanes: VoicePathLane[] = [
    {
      id: "input",
      label: "Input",
      stages: [
        state.stages["input.live"],
        ...(state.gemmaPreambleEnabled ? [state.stages["input.gemma"]] : []),
        state.stages["input.endpoint"],
      ],
    },
    {
      id: "deepseek",
      label: "DeepSeek Final Answer",
      stages: deepseekStages,
    },
    {
      id: "qwen",
      label: "Qwen Speech",
      stages: [
        ...(state.gemmaPreambleEnabled
          ? [state.stages["qwen.preamble"]]
          : []),
        qwenAnswer,
        state.stages["qwen.playback"],
      ],
    },
  ];
  if (state.gemmaPreambleEnabled) {
    lanes.splice(1, 0, {
      id: "gemma",
      label: "Gemma 4 12B Preamble",
      stages: GEMMA_STAGE_IDS.map((id) => state.stages[id]),
    });
  }
  return lanes;
}

export function gemmaRuntimeEnabled(state: unknown): boolean {
  if (typeof state !== "string") return false;
  return ["configured", "ready", "reachable", "enabled"].includes(
    state.trim().toLocaleLowerCase(),
  );
}

export function isSpeechInterruptKind(kind: string): boolean {
  return [
    "speech.interrupt",
    "input.speech.interrupt",
    "user.speech.interrupt",
  ].includes(kind);
}

export function isRecoverableTranscriptCaptureError(
  code: unknown,
): boolean {
  return (
    code === "input.empty_transcript" ||
    code === "input.transcription_failed"
  );
}

export function gemmaInputModeLabel(mode: GemmaInputMode): string {
  const labels: Record<GemmaInputMode, string> = {
    stable_text: "Stable text",
    audio_preview: "3s audio preview",
    endpoint_audio: "Endpoint audio",
  };
  return labels[mode];
}

export function gemmaInputModeDescription(mode: GemmaInputMode): string {
  const descriptions: Record<GemmaInputMode, string> = {
    stable_text: "Start Gemma from the first usable stable transcript phrase.",
    audio_preview: "Give Gemma an independent three-second PCM preview.",
    endpoint_audio:
      "Give Gemma the complete captured endpoint audio without a Maya duration cutoff.",
  };
  return descriptions[mode];
}

export function normalizeGemmaInputMode(
  value: unknown,
  fallback: GemmaInputMode = "endpoint_audio",
): GemmaInputMode {
  return typeof value === "string" &&
    GEMMA_INPUT_MODES.includes(value as GemmaInputMode)
    ? (value as GemmaInputMode)
    : fallback;
}

export function voiceRuntimeMetadata(
  value: unknown,
  fallback?: Partial<{
    gemmaModel: string;
    deepseekModel: string;
  }>,
): VoiceRuntimeMetadata {
  const root = isRecord(value) ? value : {};
  const localVoice = isRecord(root.localVoice) ? root.localVoice : root;
  const gemma = firstRecord(localVoice.gemma, root.gemma);
  const author = firstRecord(
    localVoice.authoritativeAuthor,
    localVoice.authoritative_author,
    root.authoritativeAuthor,
    root.authoritative_author,
  );
  const inputModes = arrayField(gemma, "inputModes", "input_modes")
    .flatMap((mode): GemmaInputMode[] =>
      typeof mode === "string" &&
      GEMMA_INPUT_MODES.includes(mode as GemmaInputMode)
        ? [mode as GemmaInputMode]
        : [],
    )
    .filter((mode, index, values) => values.indexOf(mode) === index);
  const advertisedInputModes =
    inputModes.length > 0 ? inputModes : [...GEMMA_INPUT_MODES];
  const requestedDefault = normalizeGemmaInputMode(
    field(gemma, "defaultInputMode", "default_input_mode") ??
      field(localVoice, "gemmaInputMode", "gemma_input_mode"),
  );
  const defaultInputMode = advertisedInputModes.includes(requestedDefault)
    ? requestedDefault
    : advertisedInputModes[0];
  return {
    gemma: {
      state: stringField(gemma, "state", "status") ?? "unknown",
      preambleEnabled:
        booleanField(gemma, "preambleEnabled", "preamble_enabled") ?? false,
      model:
        stringField(gemma, "model", "modelId", "model_id") ??
        fallback?.gemmaModel ??
        "Gemma 4 12B",
      revision: stringField(gemma, "revision", "commit", "sha") ?? null,
      inputModes: advertisedInputModes,
      defaultInputMode,
    },
    authoritativeAuthor: {
      provider: "deepseek",
      model:
        stringField(author, "model", "modelId", "model_id") ??
        fallback?.deepseekModel ??
        "DeepSeek",
    },
  };
}

export function formatVoiceElapsed(elapsedMs: number): string {
  if (!Number.isFinite(elapsedMs)) return "";
  const normalized = Math.max(0, elapsedMs);
  if (Number.isInteger(normalized)) return `${normalized} ms`;
  return `${normalized.toFixed(1).replace(/\.0$/, "")} ms`;
}

function updateStage(
  state: VoicePathState,
  id: VoicePathStageId,
  stageState: VoicePathStageState,
  elapsedMs?: number | null,
  detail?: string | null,
  stateDetail?: string,
): VoicePathState {
  const current = state.stages[id];
  const nextStage = {
    ...current,
    state: stageState,
    elapsedMs:
      elapsedMs === undefined || elapsedMs === null
        ? current.elapsedMs
        : elapsedMs,
    detail: detail === undefined ? current.detail : detail,
  };
  return {
    ...state,
    detail: stateDetail ?? state.detail,
    stages: { ...state.stages, [id]: nextStage },
  };
}

function completeGemmaThrough(
  state: VoicePathState,
  id: VoicePathStageId,
  elapsedMs?: number | null,
): VoicePathState {
  let next = state;
  for (const stageId of GEMMA_STAGE_IDS) {
    next = updateStage(
      next,
      stageId,
      "done",
      stageId === id ? elapsedMs : undefined,
    );
    if (stageId === id) break;
  }
  return next;
}

function completeDeepSeekThrough(
  state: VoicePathState,
  id: VoicePathStageId,
  elapsedMs?: number | null,
): VoicePathState {
  let next = state;
  for (const stageId of DEEPSEEK_STAGE_IDS) {
    next = updateStage(
      next,
      stageId,
      "done",
      stageId === id ? elapsedMs : undefined,
    );
    if (stageId === id) break;
  }
  return next;
}

function failStage(
  state: VoicePathState,
  id: VoicePathStageId,
  elapsedMs: number | null,
  reason: string | null,
): VoicePathState {
  let next = state;
  const gemmaIndex = GEMMA_STAGE_IDS.indexOf(id);
  if (gemmaIndex >= 0) {
    for (let index = 0; index < gemmaIndex; index += 1) {
      next = updateStage(next, GEMMA_STAGE_IDS[index], "done");
    }
  }
  const deepseekIndex = DEEPSEEK_STAGE_IDS.indexOf(id);
  if (deepseekIndex >= 0) {
    for (let index = 0; index < deepseekIndex; index += 1) {
      next = updateStage(next, DEEPSEEK_STAGE_IDS[index], "done");
    }
  }
  if (id === "qwen.preamble") {
    next = completeGemmaThrough(next, "gemma.clause");
  } else if (id === "qwen.answer") {
    next = completeDeepSeekThrough(next, "deepseek.clause");
  }
  return updateStage(
    next,
    id,
    "error",
    elapsedMs,
    reason ? reasonLabel(reason) : "failed",
  );
}

function withDetail(state: VoicePathState, detail: string): VoicePathState {
  return state.detail === detail ? state : { ...state, detail };
}

function preambleFailureStage(
  reason: string | null,
  state: VoicePathState,
): VoicePathStageId {
  const normalized = normalizeReason(reason);
  if (
    [
      "cancelled",
      "canceled",
      "authoritative_ready_first",
      "deepseek_ready_first",
      "barge_in",
      "session_closed",
    ].includes(normalized)
  ) {
    return activePreambleStage(state);
  }
  if (
    [
      "no_eligible_stable_prefix",
      "stable_prefix_unavailable",
      "audio_preview_unavailable",
      "audio_limit_exceeded",
      "input_unavailable",
    ].includes(normalized)
  ) {
    return "input.gemma";
  }
  if (
    [
      "author_not_ready_at_endpoint",
      "requested_too_late",
      "blank_author_output",
      "blank_output",
      "empty_output",
      "author_empty",
      "author_timeout",
    ].includes(normalized)
  ) {
    return "gemma.first_text";
  }
  if (
    [
      "invalid_json",
      "invalid_kind",
      "unsafe_bridge",
      "voice_bridge_contract_invalid",
      "malformed_output",
      "contract_unrecoverable",
      "author_chose_none",
      "incomplete_clause",
    ].includes(normalized)
  ) {
    return "gemma.clause";
  }
  if (
    [
      "basis_diverged",
      "late_pivot",
      "asr_reset",
      "stable_basis_diverged",
      "transcript_reset",
      "endpoint_validation_failed",
      "contradicted",
    ].includes(normalized)
  ) {
    return "gemma.validation";
  }
  if (
    [
      "audio_not_ready_at_endpoint",
      "audio_preparation_failed",
      "audio_deadline_missed",
      "tts_segmentation_failure",
      "tts_input_failure",
      "qwen_failure",
    ].includes(normalized)
  ) {
    return "qwen.preamble";
  }
  if (normalized.includes("playback")) return "qwen.playback";
  return activePreambleStage(state);
}

function answerFailureStage(reason: string | null): VoicePathStageId {
  const normalized = normalizeReason(reason);
  if (
    normalized.includes("header") ||
    normalized.includes("delivery") ||
    normalized.includes("contract") ||
    normalized.includes("json")
  ) {
    return "deepseek.header";
  }
  if (
    normalized.includes("tts") ||
    normalized.includes("qwen") ||
    normalized.includes("segment")
  ) {
    return "qwen.answer";
  }
  if (normalized.includes("playback")) return "qwen.playback";
  if (normalized.includes("empty") || normalized.includes("blank")) {
    return "deepseek.first_text";
  }
  return "deepseek.request";
}

function activePreambleStage(state: VoicePathState): VoicePathStageId {
  const candidates: VoicePathStageId[] = [
    "qwen.playback",
    "qwen.preamble",
    "gemma.validation",
    "gemma.clause",
    "gemma.first_text",
    "gemma.request",
    "input.gemma",
  ];
  return (
    candidates.find((id) => state.stages[id].state === "active") ??
    "gemma.request"
  );
}

function activeResponseStage(state: VoicePathState): VoicePathStageId {
  const candidates: VoicePathStageId[] = [
    "qwen.playback",
    "qwen.answer",
    "deepseek.clause",
    "deepseek.first_text",
    "deepseek.request",
  ];
  return (
    candidates.find((id) => state.stages[id].state === "active") ??
    "deepseek.request"
  );
}

function preambleFailureLabel(reason: string | null): string {
  const labels: Record<string, string> = {
    no_eligible_stable_prefix: "No eligible stable prefix",
    stable_prefix_unavailable: "Stable text unavailable",
    audio_preview_unavailable: "Audio preview unavailable",
    audio_limit_exceeded: "Gemma audio hit a legacy duration limit",
    author_not_ready_at_endpoint: "Gemma still running at endpoint",
    requested_too_late: "Gemma request started too late",
    blank_author_output: "Gemma returned blank output",
    blank_output: "Gemma returned blank output",
    empty_output: "Gemma returned blank output",
    author_empty: "Gemma returned blank output",
    author_timeout: "Gemma timed out",
    incomplete_clause: "Gemma returned no complete clause",
    malformed_output: "Gemma output was malformed",
    contract_unrecoverable: "Gemma output contract was unrecoverable",
    unsafe_bridge: "Gemma preamble failed safety validation",
    basis_diverged: "Final transcript contradicted the preamble basis",
    endpoint_validation_failed: "Preamble failed endpoint validation",
    audio_not_ready_at_endpoint: "Qwen preamble PCM was late at endpoint",
    audio_preparation_failed: "Qwen produced no usable preamble audio",
    tts_segmentation_failure: "Qwen preamble segmentation failed",
    tts_input_failure: "Qwen rejected the preamble input",
    playback_failure: "Preamble playback failed",
    cancelled: "Gemma preamble cancelled",
    canceled: "Gemma preamble cancelled",
  };
  const normalized = normalizeReason(reason);
  return labels[normalized] ?? `Gemma preamble stopped · ${reasonLabel(normalized)}`;
}

function answerFailureLabel(reason: string | null): string {
  const normalized = normalizeReason(reason);
  const labels: Record<string, string> = {
    full_answer_contract_failure: "DeepSeek delivery contract failed",
    header_invalid: "DeepSeek delivery header was invalid",
    blank_output: "DeepSeek returned blank output",
    tts_segmentation_failure: "Qwen answer segmentation failed",
    tts_input_failure: "Qwen rejected the answer input",
    playback_failure: "Answer playback failed",
  };
  return labels[normalized] ?? `DeepSeek final answer failed · ${reasonLabel(normalized)}`;
}

function deliverySourceLabel(source: string): string {
  const normalized = normalizeReason(source);
  const labels: Record<string, string> = {
    deepseek: "DeepSeek",
    gemma_rescue: "Gemma rescue",
    neutral_deadline: "Neutral deadline",
    mixed: "Mixed",
    fallback: "Fallback",
  };
  return labels[normalized] ?? reasonLabel(normalized);
}

function eventAuthorityRole(
  event: Record<string, unknown>,
): "non_authoritative_preamble" | "authoritative_answer" {
  const role = normalizeReason(
    stringField(
      event,
      "authorityRole",
      "authority_role",
      "segmentKind",
      "segment_kind",
      "voiceSegmentKind",
      "voice_segment_kind",
    ),
  );
  return role === "non_authoritative_preamble" ||
    role === "preamble" ||
    role === "bridge"
    ? "non_authoritative_preamble"
    : "authoritative_answer";
}

function transcriptRecognizerLabel(
  event: Record<string, unknown>,
  fallback: string,
): string {
  const model = firstRecord(
    field(event, "model", "recognizerModel", "recognizer_model"),
  );
  const signature = normalizeReason(
    [
      stringField(event, "source", "recognizer", "provider"),
      stringField(model, "id", "name", "model", "modelId", "model_id"),
    ]
      .filter(Boolean)
      .join(" "),
  );
  if (signature.includes("faster_whisper")) return "GPU Faster Whisper";
  if (signature.includes("gemma")) return "Gemma 4 12B";
  return fallback;
}

function timingDetail(label: string, elapsedMs: number | null): string {
  return `${label}${formatTimingSuffix(elapsedMs)}`;
}

function formatTimingSuffix(elapsedMs: number | null): string {
  return elapsedMs === null ? "" : ` · ${formatVoiceElapsed(elapsedMs)}`;
}

function eventElapsedMs(event: Record<string, unknown>): number | null {
  return numberField(
    event,
    "elapsedMs",
    "elapsed_ms",
    "stageElapsedMs",
    "stage_elapsed_ms",
    "durationMs",
    "duration_ms",
    "latencyMs",
    "latency_ms",
  ) ?? null;
}

function flattenEvent(event: Record<string, unknown>): Record<string, unknown> {
  const payload = isRecord(event.payload) ? event.payload : {};
  const data = isRecord(event.data) ? event.data : {};
  return { ...payload, ...data, ...event };
}

function eventKind(event: Record<string, unknown>): string {
  const raw =
    stringField(event, "type", "eventType", "event_type", "event", "kind") ??
    "";
  return raw
    .trim()
    .toLocaleLowerCase()
    .replace(/[\s_:/-]+/g, ".")
    .replace(/\.+/g, ".");
}

function kindIs(kind: string, ...aliases: string[]): boolean {
  return aliases.includes(kind);
}

function stringField(
  event: Record<string, unknown>,
  ...names: string[]
): string | undefined {
  for (const name of names) {
    const value = event[name];
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return undefined;
}

function numberField(
  event: Record<string, unknown>,
  ...names: string[]
): number | undefined {
  for (const name of names) {
    const value = event[name];
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return undefined;
}

function booleanField(
  event: Record<string, unknown>,
  ...names: string[]
): boolean | undefined {
  for (const name of names) {
    const value = event[name];
    if (typeof value === "boolean") return value;
  }
  return undefined;
}

function arrayField(
  event: Record<string, unknown>,
  ...names: string[]
): unknown[] {
  for (const name of names) {
    const value = event[name];
    if (Array.isArray(value)) return value;
  }
  return [];
}

function field(event: Record<string, unknown>, ...names: string[]): unknown {
  for (const name of names) {
    if (event[name] !== undefined) return event[name];
  }
  return undefined;
}

function normalizeReason(reason: string | null | undefined): string {
  return (reason ?? "unspecified_failure")
    .trim()
    .toLocaleLowerCase()
    .replace(/[\s:./-]+/g, "_")
    .replace(/_+/g, "_");
}

function reasonLabel(reason: string): string {
  return reason.replaceAll("_", " ");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function firstRecord(...values: unknown[]): Record<string, unknown> {
  for (const value of values) {
    if (isRecord(value)) return value;
  }
  return {};
}
