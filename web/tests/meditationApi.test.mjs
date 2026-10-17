import assert from "node:assert/strict";
import test from "node:test";

import {
  getMeditation,
  MEDITATION_API_VERSION,
  MEDITATION_RESTART_REQUIRED_MESSAGE,
  queueMeditationFocus,
  runMeditation,
} from "../src/api.ts";

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function withFetch(mock, callback) {
  const original = globalThis.fetch;
  globalThis.fetch = mock;
  try {
    return await callback();
  } finally {
    globalThis.fetch = original;
  }
}

test("Meditation run never falls back to the legacy mutating route", async () => {
  const calls = [];
  await withFetch(
    async (url, init) => {
      calls.push({ url: String(url), init });
      return jsonResponse({ detail: "Not Found" }, 404);
    },
    async () => {
      await assert.rejects(
        runMeditation(),
        (error) =>
          error instanceof Error &&
          error.message === MEDITATION_RESTART_REQUIRED_MESSAGE,
      );
    },
  );

  assert.deepEqual(
    calls.map((call) => call.url),
    ["/api/meditation/run"],
  );
  assert.equal(calls[0].init.method, "POST");
});

test("Meditation focus never falls back to the legacy mutating route", async () => {
  const calls = [];
  await withFetch(
    async (url, init) => {
      calls.push({ url: String(url), init });
      return jsonResponse({ detail: "Not Found" }, 404);
    },
    async () => {
      await assert.rejects(
        queueMeditationFocus("Inspect this pattern.", "It is timely.", 2),
        (error) =>
          error instanceof Error &&
          error.message === MEDITATION_RESTART_REQUIRED_MESSAGE,
      );
    },
  );

  assert.deepEqual(
    calls.map((call) => call.url),
    ["/api/meditation/focus"],
  );
  assert.equal(calls[0].init.method, "POST");
});

test("legacy Meditation state is read-only and clearly requires restart", async () => {
  const calls = [];
  const legacyState = {
    reviewProvider: {
      provider: "deepseek",
      model: "deepseek-v4-flash",
      configured: true,
    },
    recentRuns: [],
  };
  await withFetch(
    async (url) => {
      calls.push(String(url));
      if (url === "/api/meditation") {
        return jsonResponse({ detail: "Not Found" }, 404);
      }
      assert.equal(url, "/api/background");
      return jsonResponse(legacyState);
    },
    async () => {
      const state = await getMeditation();
      assert.deepEqual(state.reviewProvider, legacyState.reviewProvider);
      assert.deepEqual(state.compatibility, {
        meditationApiVersion: null,
        restartRequired: true,
        mutationsAllowed: false,
        message: MEDITATION_RESTART_REQUIRED_MESSAGE,
      });
    },
  );

  assert.deepEqual(calls, ["/api/meditation", "/api/background"]);
});

test("current Meditation capability enables mutations without legacy access", async () => {
  const calls = [];
  await withFetch(
    async (url) => {
      calls.push(String(url));
      assert.equal(url, "/api/meditation");
      return jsonResponse({
        apiCapabilities: { meditation: MEDITATION_API_VERSION },
        provider: {
          provider: "deepseek",
          model: "deepseek-v4-flash",
          configured: true,
        },
      });
    },
    async () => {
      const state = await getMeditation();
      assert.deepEqual(state.compatibility, {
        meditationApiVersion: MEDITATION_API_VERSION,
        restartRequired: false,
        mutationsAllowed: true,
        message: null,
      });
    },
  );

  assert.deepEqual(calls, ["/api/meditation"]);
});
