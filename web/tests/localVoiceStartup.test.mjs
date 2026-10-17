import assert from "node:assert/strict";
import test from "node:test";

import {
  formatStartupElapsed,
  unavailableVoiceStartupProgress,
  voiceReadyDeadlineMs,
  VOICE_INITIAL_READY_TIMEOUT_MS,
  VOICE_REPORTED_READY_TIMEOUT_MS,
  voiceStartupProgress,
  waitingVoiceStartupProgress,
} from "../src/localVoiceStartup.ts";

test("advances fallback startup time before the supervisor reports", () => {
  const progress = waitingVoiceStartupProgress(7.4);

  assert.equal(progress.phase, "supervisor_starting");
  assert.equal(progress.elapsedSeconds, 7);
  assert.equal(formatStartupElapsed(progress.elapsedSeconds), "7s");
  assert.ok(progress.steps.some((step) => step.id === "gemma_runtime"));
});

test("extends readiness only after the supervisor reports progress", () => {
  const startedAt = 42_000;

  assert.equal(
    voiceReadyDeadlineMs(startedAt, false),
    startedAt + VOICE_INITIAL_READY_TIMEOUT_MS,
  );
  assert.equal(
    voiceReadyDeadlineMs(startedAt, true),
    startedAt + VOICE_REPORTED_READY_TIMEOUT_MS,
  );
  assert.ok(VOICE_REPORTED_READY_TIMEOUT_MS > VOICE_INITIAL_READY_TIMEOUT_MS);
});

test("surfaces an unavailable supervisor with its connection failure", () => {
  const progress = unavailableVoiceStartupProgress(
    {
      state: "unavailable",
      error: "The local voice sidecar did not accept a connection (ConnectError).",
    },
    31,
  );

  assert.equal(progress?.phase, "unavailable");
  assert.equal(progress?.label, "Local voice supervisor did not start");
  assert.match(progress?.detail ?? "", /ConnectError/);
  assert.equal(progress?.elapsedSeconds, 31);
});

test("preserves sidecar-authored startup progress", () => {
  const progress = voiceStartupProgress({
    state: "starting",
    sidecar: {
      startup: {
        phase: "loading_model_weights",
        label: "Loading Qwen model weights",
        detail: "Loading the pinned model.",
        elapsedSeconds: 62,
        steps: [
          { id: "supervisor", label: "WSL supervisor", state: "complete" },
          { id: "model_weights", label: "Model weights", state: "active" },
        ],
      },
    },
  });

  assert.equal(progress?.phase, "loading_model_weights");
  assert.equal(formatStartupElapsed(progress?.elapsedSeconds ?? 0), "1m 02s");
  assert.deepEqual(
    progress?.steps.map((step) => step.state),
    ["complete", "active"],
  );
});
