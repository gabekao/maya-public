import assert from "node:assert/strict";
import test from "node:test";

import {
  GEMMA_INPUT_MODES,
  formatVoiceElapsed,
  gemmaInputModeDescription,
  gemmaRuntimeEnabled,
  initialVoicePathState,
  isRecoverableTranscriptCaptureError,
  isSpeechInterruptKind,
  normalizeGemmaInputMode,
  reduceVoicePath,
  voicePathLanes,
  voiceRuntimeMetadata,
} from "../src/localVoicePath.ts";

function apply(state, type, fields = {}) {
  return reduceVoicePath(state, {
    type: "server_event",
    event: { type, ...fields },
  });
}

test("exposes all three explicit Gemma evaluation modes", () => {
  assert.deepEqual(GEMMA_INPUT_MODES, [
    "stable_text",
    "audio_preview",
    "endpoint_audio",
  ]);
  assert.equal(normalizeGemmaInputMode("stable_text"), "stable_text");
  assert.equal(normalizeGemmaInputMode("audio_preview"), "audio_preview");
  assert.equal(normalizeGemmaInputMode("endpoint_audio"), "endpoint_audio");
  assert.equal(normalizeGemmaInputMode("not-a-mode"), "endpoint_audio");
  assert.doesNotMatch(gemmaInputModeDescription("stable_text"), /moonshine/i);
});

test("interrupts browser playback only for the qualified speech event", () => {
  assert.equal(isSpeechInterruptKind("speech.start"), false);
  assert.equal(isSpeechInterruptKind("input.speech.start"), false);
  assert.equal(isSpeechInterruptKind("speech.interrupt"), true);
  assert.equal(isSpeechInterruptKind("input.speech.interrupt"), true);
  assert.equal(isSpeechInterruptKind("user.speech.interrupt"), true);
});

test("keeps recoverable endpoint capture failures in listening mode", () => {
  assert.equal(
    isRecoverableTranscriptCaptureError("input.empty_transcript"),
    true,
  );
  assert.equal(
    isRecoverableTranscriptCaptureError("input.transcription_failed"),
    true,
  );
  assert.equal(
    isRecoverableTranscriptCaptureError("input_sidecar_error"),
    false,
  );
});

test("consumes Gemma and authoritative DeepSeek metadata from voice status", () => {
  const metadata = voiceRuntimeMetadata({
    state: "ready",
    gemma: {
      state: "ready",
      preambleEnabled: false,
      model: "gemma-4-12B",
      revision: "4b4a2c1d",
      inputModes: ["audio_preview", "endpoint_audio"],
      defaultInputMode: "audio_preview",
    },
    authoritativeAuthor: {
      provider: "deepseek",
      model: "deepseek-chat",
    },
  });

  assert.deepEqual(metadata.gemma.inputModes, [
    "audio_preview",
    "endpoint_audio",
  ]);
  assert.equal(metadata.gemma.defaultInputMode, "audio_preview");
  assert.equal(metadata.gemma.revision, "4b4a2c1d");
  assert.equal(metadata.gemma.preambleEnabled, false);
  assert.equal(metadata.authoritativeAuthor.provider, "deepseek");
  assert.equal(metadata.authoritativeAuthor.model, "deepseek-chat");
});

test("uses the explicit preamble capability independently of Gemma runtime state", () => {
  const speechOnly = voiceRuntimeMetadata({
    gemma: {
      state: "ready",
      preambleEnabled: false,
    },
  });
  const legacyEnabled = voiceRuntimeMetadata({
    gemma: {
      state: "configured",
      preamble_enabled: true,
    },
  });
  const unspecified = voiceRuntimeMetadata({
    gemma: {
      state: "ready",
    },
  });

  assert.equal(speechOnly.gemma.preambleEnabled, false);
  assert.equal(legacyEnabled.gemma.preambleEnabled, true);
  assert.equal(unspecified.gemma.preambleEnabled, false);
});

test("hides disabled Gemma preamble stages while preserving legacy evaluation mode", () => {
  const disabled = initialVoicePathState("endpoint_audio", false);
  const disabledLanes = voicePathLanes(disabled);

  assert.equal(gemmaRuntimeEnabled("disabled"), false);
  assert.equal(gemmaRuntimeEnabled("unknown"), false);
  assert.equal(gemmaRuntimeEnabled(undefined), false);
  assert.equal(gemmaRuntimeEnabled(null), false);
  assert.equal(gemmaRuntimeEnabled("configured"), true);
  assert.equal(gemmaRuntimeEnabled("ready"), true);
  assert.equal(initialVoicePathState().gemmaPreambleEnabled, false);
  assert.equal(disabled.detail, "Waiting for speech");
  assert.deepEqual(
    disabledLanes.map((lane) => lane.label),
    ["Input", "DeepSeek Final Answer", "Qwen Speech"],
  );
  assert.deepEqual(
    disabledLanes.find((lane) => lane.id === "input").stages.map(
      (stage) => stage.label,
    ),
    ["Live speech", "Whisper + Gemma perception"],
  );
  assert.deepEqual(
    disabledLanes.find((lane) => lane.id === "qwen").stages.map(
      (stage) => stage.label,
    ),
    ["Answer PCM", "Playback"],
  );

  const legacyLanes = voicePathLanes(
    initialVoicePathState("endpoint_audio", true),
  );
  assert.equal(
    legacyLanes.some((lane) => lane.label === "Gemma 4 12B Preamble"),
    true,
  );
});

test("reveals an adopted DeepSeek early start only at endpoint response start", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "assistant.response.start", {
    speculationAdopted: true,
  });
  state = apply(state, "assistant.answer.requested");

  assert.equal(state.deepseekSpeculationAdopted, true);
  assert.equal(state.stages["deepseek.request"].state, "active");
  assert.equal(
    state.stages["deepseek.request"].detail,
    "Pre-endpoint work adopted",
  );
  assert.equal(state.detail, "DeepSeek early start adopted");
  assert.equal(
    voicePathLanes(state)
      .find((lane) => lane.id === "deepseek")
      .stages.find((stage) => stage.id === "deepseek.request").label,
    "Early start adopted",
  );
});

test("distinguishes reused speculative Qwen PCM on authoritative audio start", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "audio.start", {
    authorityRole: "authoritative_answer",
    speculativePcmReused: true,
  });

  assert.equal(state.qwenSpeculativePcmReused, true);
  assert.equal(
    state.stages["qwen.answer"].detail,
    "Pre-endpoint speculative PCM reused",
  );
  assert.equal(state.detail, "Qwen speculative PCM reused");
  assert.equal(
    voicePathLanes(state)
      .find((lane) => lane.id === "qwen")
      .stages.find((stage) => stage.id === "qwen.answer").label,
    "Reused answer PCM",
  );
});

test("keeps the endpoint active while Whisper transcribes and Gemma perceives", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "speech.start");
  state = apply(state, "speech.end", { elapsedMs: 1000 });

  assert.equal(state.stages["input.live"].state, "done");
  assert.equal(state.stages["input.endpoint"].state, "active");
  assert.equal(
    state.stages["input.endpoint"].detail,
    "Whisper transcribing; Gemma perceiving delivery",
  );
  assert.equal(state.detail, "Whisper transcribing; Gemma perceiving delivery");

  state = apply(state, "transcript.primary.started", {
    elapsedMs: 1010,
    source: "gemma_e4",
    model: {
      id: "google/gemma-4-12b-it",
      device: "cuda",
    },
  });

  assert.equal(state.stages["input.endpoint"].state, "active");
  assert.equal(
    state.stages["input.endpoint"].detail,
    "Gemma 4 12B transcribing",
  );
  assert.equal(state.detail, "Gemma 4 12B transcribing · 1010 ms");

  state = apply(state, "transcript.final", {
    elapsedMs: 1380,
    source: "gemma_e4",
  });

  assert.equal(state.stages["input.endpoint"].state, "done");
  assert.equal(state.stages["input.endpoint"].elapsedMs, 1380);
  assert.equal(
    state.stages["input.endpoint"].detail,
    "Gemma 4 12B final transcript",
  );
  assert.equal(state.detail, "Gemma 4 12B transcript ready · 1380 ms");
});

test("returns to listening when endpoint evidence contains no speech", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "speech.start");
  state = apply(state, "speech.end", { elapsedMs: 200 });
  state = apply(state, "transcript.no_speech", {
    elapsedMs: 215,
    reason: "insufficient_acoustic_evidence",
  });

  assert.equal(state.stages["input.live"].state, "pending");
  assert.equal(state.stages["input.endpoint"].state, "pending");
  assert.equal(state.stages["deepseek.request"].state, "pending");
  assert.equal(state.detail, "No speech detected · still listening · 215 ms");
});

test("truthfully identifies the explicit GPU Faster Whisper rollback path", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "speech.end", { elapsedMs: 1000 });

  assert.equal(state.stages["input.endpoint"].state, "active");

  state = apply(state, "transcript.primary.started", {
    elapsedMs: 1005,
    source: "faster_whisper_gpu",
  });
  assert.equal(
    state.stages["input.endpoint"].detail,
    "GPU Faster Whisper transcribing",
  );

  state = apply(state, "transcript.final", {
    elapsedMs: 1015,
    source: "faster_whisper_gpu",
  });

  assert.equal(state.stages["input.endpoint"].state, "done");
  assert.equal(
    state.stages["input.endpoint"].detail,
    "GPU Faster Whisper final transcript",
  );
  assert.equal(
    state.detail,
    "GPU Faster Whisper transcript ready · 1015 ms",
  );
  assert.doesNotMatch(JSON.stringify(state), /moonshine/i);
});

test("preserves transcript.completed as a terminal transcript alias", () => {
  let state = initialVoicePathState("endpoint_audio", false);
  state = apply(state, "speech.end", { elapsedMs: 1000 });
  state = apply(state, "transcript.completed", {
    elapsedMs: 1400,
    source: "gemma_e4",
  });

  assert.equal(state.stages["input.endpoint"].state, "done");
  assert.equal(
    state.stages["input.endpoint"].detail,
    "Gemma 4 12B final transcript",
  );
});

test("preserves successful-but-late author, Qwen, and playback timings", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "speech.start");
  state = apply(state, "transcript.stable", { elapsedMs: 480 });
  state = apply(state, "assistant.preamble.requested", { elapsedMs: 0 });
  state = apply(state, "assistant.preamble.first_text", { elapsedMs: 1580 });
  state = apply(state, "assistant.preamble.clause_ready", { elapsedMs: 1694 });
  state = apply(state, "assistant.preamble.audio_started", { elapsedMs: 1710 });
  state = apply(state, "assistant.preamble.audio_ready", { elapsedMs: 5903 });
  state = apply(state, "speech.end", { elapsedMs: 6008 });
  state = apply(state, "assistant.preamble.validated", { elapsedMs: 11 });
  state = apply(state, "assistant.preamble.played", { elapsedMs: 1100 });

  assert.equal(state.stages["gemma.first_text"].state, "done");
  assert.equal(state.stages["gemma.first_text"].elapsedMs, 1580);
  assert.equal(state.stages["qwen.preamble"].state, "done");
  assert.equal(state.stages["qwen.preamble"].elapsedMs, 5903);
  assert.equal(state.stages["gemma.played"].state, "done");
  assert.equal(state.stages["gemma.played"].elapsedMs, 1100);
  assert.match(state.detail, /1,?100|1100/);
});

test("marks a late running author at Gemma first-text, not Qwen", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "speech.start");
  state = apply(state, "transcript.stable", { elapsedMs: 0 });
  state = apply(state, "assistant.preamble.requested", { elapsedMs: 0 });
  state = apply(state, "speech.end", { elapsedMs: 1530 });
  state = apply(state, "assistant.preamble.discarded", {
    reason: "author_not_ready_at_endpoint",
    elapsedMs: 1530,
  });

  assert.equal(state.stages["gemma.request"].state, "done");
  assert.equal(state.stages["gemma.first_text"].state, "error");
  assert.equal(state.stages["gemma.first_text"].elapsedMs, 1530);
  assert.equal(state.stages["qwen.preamble"].state, "pending");
  assert.match(state.detail, /still running at endpoint/);
});

test("classifies blank Gemma output separately from a late trigger", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "speech.start");
  state = apply(state, "transcript.stable", { elapsedMs: 0 });
  state = apply(state, "gemma.started", { elapsedMs: 0 });
  state = apply(state, "gemma.failed", {
    reason: "blank_author_output",
    elapsedMs: 1378,
  });

  assert.equal(state.stages["gemma.first_text"].state, "error");
  assert.equal(state.stages["gemma.first_text"].detail, "blank author output");
  assert.equal(state.stages["gemma.first_text"].elapsedMs, 1378);
  assert.match(state.detail, /blank output/);
});

test("classifies actual empty and incomplete Gemma wire outcomes at their source stages", () => {
  const cases = [
    ["empty_output", "gemma.first_text", "blank output"],
    ["incomplete_clause", "gemma.clause", "no complete clause"],
  ];

  for (const [reason, expectedStage, expectedDetail] of cases) {
    let state = initialVoicePathState("stable_text");
    state = apply(state, "assistant.preamble.requested", { elapsedMs: 0 });
    state = apply(state, "assistant.preamble.discarded", {
      reason,
      elapsedMs: 1378,
    });

    assert.equal(state.stages[expectedStage].state, "error", reason);
    assert.equal(state.stages[expectedStage].elapsedMs, 1378, reason);
    assert.match(state.detail, new RegExp(expectedDetail), reason);
  }
});

test("accepts the sidecar Gemma event vocabulary without losing exact timings", () => {
  let state = initialVoicePathState("audio_preview");
  state = apply(state, "gemma.started", { elapsedMs: 3 });
  state = apply(state, "gemma.text.delta", {
    delta: "I",
    elapsedMs: 48,
  });
  state = apply(state, "gemma.clause.ready", {
    text: "I can start with the part that's already clear.",
    elapsedMs: 112.25,
  });
  state = apply(state, "gemma.completed", {
    clauseCount: 1,
    elapsedMs: 128,
  });

  assert.equal(state.stages["gemma.request"].elapsedMs, 3);
  assert.equal(state.stages["gemma.first_text"].elapsedMs, 48);
  assert.equal(state.stages["gemma.clause"].elapsedMs, 112.25);
  assert.equal(state.stages["qwen.preamble"].state, "active");
  assert.match(state.detail, /128 ms/);
});

test("keeps endpoint validation, Qwen input, and playback failures distinct", () => {
  const failures = [
    ["basis_diverged", "gemma.validation"],
    ["tts_input_failure", "qwen.preamble"],
    ["playback_failure", "qwen.playback"],
  ];

  for (const [reason, expectedStage] of failures) {
    let state = initialVoicePathState("audio_preview");
    state = apply(state, "assistant.preamble.requested");
    state = apply(state, "assistant.preamble.discarded", {
      reason,
      elapsedMs: 42.5,
    });
    assert.equal(state.stages[expectedStage].state, "error", reason);
    assert.equal(state.stages[expectedStage].elapsedMs, 42.5, reason);
  }
});

test("does not overwrite rejected endpoint validation as a passed preamble", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "assistant.preamble.requested", { elapsedMs: 10 });
  state = apply(state, "assistant.preamble.discarded", {
    reason: "basis_diverged",
    elapsedMs: 20,
  });
  state = apply(state, "assistant.preamble.validated", {
    accepted: false,
    reason: "basis_diverged",
    elapsedMs: 21,
  });

  assert.equal(state.stages["gemma.validation"].state, "error");
  assert.equal(state.stages["gemma.validation"].elapsedMs, 21);
  assert.equal(state.stages["gemma.validation"].detail, "basis diverged");
  assert.match(state.detail, /contradicted the preamble basis/);
  assert.doesNotMatch(state.detail, /passed endpoint validation/);
});

test("labels the fixed authority path independently of the conversation model picker", () => {
  const lanes = voicePathLanes(initialVoicePathState("endpoint_audio", true));
  assert.deepEqual(
    lanes.map((lane) => lane.label),
    [
      "Input",
      "Gemma 4 12B Preamble",
      "DeepSeek Final Answer",
      "Qwen Speech",
    ],
  );
  assert.equal(formatVoiceElapsed(42.5), "42.5 ms");
  assert.equal(formatVoiceElapsed(1100), "1100 ms");
});

test("attributes a timely Gemma delivery rescue at the delivery stage", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "assistant.answer.header_fallback", {
    deliveryPlanSource: "neutral_deadline",
    elapsedMs: 350,
  });
  state = apply(state, "assistant.answer.delivery_rescue_applied", {
    deliveryPlanSource: "gemma_rescue",
    elapsedMs: 220,
  });

  assert.equal(state.stages["deepseek.header"].state, "done");
  assert.equal(state.stages["deepseek.header"].elapsedMs, 220);
  assert.equal(
    state.stages["deepseek.header"].detail,
    "Gemma rescue delivery",
  );
  assert.equal(state.detail, "Gemma rescue delivery plan accepted · 220 ms");
});

test("attributes a late Gemma rescue as mixed after synthesis has started", () => {
  let state = initialVoicePathState("endpoint_audio");
  state = apply(state, "assistant.answer.delivery_valid", {
    deliveryPlanSource: "mixed",
    elapsedMs: 412.5,
  });

  assert.equal(state.stages["deepseek.header"].state, "done");
  assert.equal(state.stages["deepseek.header"].elapsedMs, 412.5);
  assert.equal(state.stages["deepseek.header"].detail, "Mixed delivery");
  assert.equal(state.detail, "Mixed delivery plan accepted · 412.5 ms");
});

test("terminalizes browser playback from the server-authored acknowledgement", () => {
  let state = initialVoicePathState("stable_text");
  state = apply(state, "audio.start", {
    authorityRole: "authoritative_answer",
    elapsedMs: 500,
  });
  state = apply(state, "audio.playback.completed", {
    authorityRole: "authoritative_answer",
    elapsedMs: 765,
  });

  assert.equal(state.stages["qwen.playback"].state, "done");
  assert.equal(state.stages["qwen.playback"].elapsedMs, 765);
  assert.equal(state.stages["qwen.playback"].detail, "Playback completed");
  assert.equal(state.detail, "Playback completed · 765 ms");
});

test("shows a dropped browser fragment as a playback-stage interruption", () => {
  let state = initialVoicePathState("audio_preview");
  state = apply(state, "audio.start", {
    authorityRole: "non_authoritative_preamble",
    elapsedMs: 100,
  });
  state = apply(state, "audio.playback.interrupted", {
    authorityRole: "non_authoritative_preamble",
    reason: "client_dropped_fragment",
    elapsedMs: 140,
  });

  assert.equal(state.stages["qwen.playback"].state, "error");
  assert.equal(state.stages["qwen.playback"].elapsedMs, 140);
  assert.equal(
    state.stages["qwen.playback"].detail,
    "client dropped fragment",
  );
  assert.equal(
    state.detail,
    "Playback interrupted · client dropped fragment · 140 ms",
  );
});

test("terminalizes a cancelled response at its active Path stage", () => {
  let state = initialVoicePathState("endpoint_audio");
  state = apply(state, "assistant.answer.requested", { elapsedMs: 0 });
  state = apply(state, "response.cancelled", {
    reason: "barge_in",
    elapsedMs: 90,
  });

  assert.equal(state.stages["deepseek.request"].state, "error");
  assert.equal(state.stages["deepseek.request"].elapsedMs, 90);
  assert.equal(state.stages["deepseek.request"].detail, "barge in");
  assert.equal(state.detail, "Response cancelled · barge in · 90 ms");
});
