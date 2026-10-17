import assert from "node:assert/strict";
import test from "node:test";

import {
  appendLiveSignalSample,
  LIVE_SIGNAL_SAMPLE_COUNT,
  paddedLiveSignal,
} from "../src/localVoiceSignal.ts";

test("keeps the live microphone envelope bounded to 1.4 seconds at 20 Hz", () => {
  let signal = [];
  for (let index = 0; index < 80; index += 1) {
    signal = appendLiveSignalSample(signal, index / 79);
  }

  assert.equal(LIVE_SIGNAL_SAMPLE_COUNT, 28);
  assert.equal(signal.length, LIVE_SIGNAL_SAMPLE_COUNT);
  assert.equal(signal.at(-1), 1);
  assert.ok(signal.every((level) => level >= 0 && level <= 1));
});

test("pads an empty or short signal without mutating captured samples", () => {
  const captured = [0.25, 0.75];
  const padded = paddedLiveSignal(captured);

  assert.equal(padded.length, LIVE_SIGNAL_SAMPLE_COUNT);
  assert.deepEqual(padded.slice(-2), captured);
  assert.ok(padded.slice(0, -2).every((level) => level === 0));
  assert.deepEqual(captured, [0.25, 0.75]);
});

test("clamps invalid microphone peaks before rendering", () => {
  let signal = appendLiveSignalSample([], -1);
  signal = appendLiveSignalSample(signal, 2);
  signal = appendLiveSignalSample(signal, Number.NaN);

  assert.deepEqual(signal, [0, 1, 0]);
});
