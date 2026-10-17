import assert from "node:assert/strict";
import test from "node:test";

import {
  TranscriptRevisionConflictError,
  updateTurnTranscript,
} from "../src/api.ts";

const TURN = {
  id: "turn-1",
  sessionId: "session-1",
  ordinal: 0,
  role: "user",
  content: "Corrected transcript.",
  deliveryState: "complete",
  heardThrough: null,
  authorProvider: null,
  authorModel: null,
  reasoningContent: null,
  authorshipCycleId: null,
  voiceSegmentKind: null,
  triggeringRevisionId: null,
  transcription: {
    state: "user_corrected",
    activeRevisionId: "revision-2",
    activeRevisionNo: 2,
    source: "user",
    changed: true,
    editable: true,
  },
  triggerKind: "user_input",
  triggerRef: null,
  initiatedAt: "2026-08-05T00:00:00Z",
  createdAt: "2026-08-05T00:00:00Z",
  sources: [],
  actionReceipts: [],
};

test("patches a transcript against its active base revision", async () => {
  const originalFetch = globalThis.fetch;
  let request;
  globalThis.fetch = async (url, init) => {
    request = { url, init };
    return Response.json(TURN);
  };
  try {
    const result = await updateTurnTranscript(
      "session 1",
      "turn/1",
      "Corrected transcript.",
      "revision-1",
    );
    assert.equal(
      request.url,
      "/api/sessions/session%201/turns/turn%2F1/transcript",
    );
    assert.equal(request.init.method, "PATCH");
    assert.deepEqual(JSON.parse(request.init.body), {
      content: "Corrected transcript.",
      baseRevisionId: "revision-1",
    });
    assert.equal(result.transcription.state, "user_corrected");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("surfaces the refreshed turn on a revision conflict", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json(
      {
        detail: {
          message: "Revision conflict.",
          currentTurn: TURN,
        },
      },
      { status: 409 },
    );
  try {
    await assert.rejects(
      updateTurnTranscript(
        "session-1",
        "turn-1",
        "My preserved draft.",
        "revision-1",
      ),
      (error) => {
        assert.ok(error instanceof TranscriptRevisionConflictError);
        assert.equal(error.message, "Revision conflict.");
        assert.equal(error.currentTurn?.transcription.activeRevisionId, "revision-2");
        return true;
      },
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
