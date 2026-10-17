import assert from "node:assert/strict";
import test from "node:test";

import { filterConversations } from "../src/conversationFilter.ts";

function conversation(overrides) {
  return {
    id: "session",
    status: "closed",
    identityHash: "identity",
    continuedFromSessionId: null,
    conversationBrain: "glm",
    title: "Planning dinner",
    preview: "We discussed pasta.",
    turnCount: 2,
    transport: "text",
    startedAt: "2026-08-06T00:00:00Z",
    lastActivityAt: "2026-08-06T00:00:00Z",
    endedAt: "2026-08-06T00:10:00Z",
    spend: {
      direct: "0",
      deferred: "0",
      total: "0",
      hasUnpricedUsage: false,
      providers: [],
    },
    ...overrides,
  };
}

const conversations = [
  conversation({
    id: "active",
    status: "active",
    title: "Summer plans",
    preview: "A resumable trip conversation",
    endedAt: null,
  }),
  conversation({ id: "closed" }),
];

test("returns every conversation when filters are inactive", () => {
  assert.deepEqual(
    filterConversations(conversations, "", "all").map(({ id }) => id),
    ["active", "closed"],
  );
});

test("filters resumable conversations from active lifecycle state", () => {
  assert.deepEqual(
    filterConversations(conversations, "", "resumable").map(({ id }) => id),
    ["active"],
  );
});

test("filters closed conversations", () => {
  assert.deepEqual(
    filterConversations(conversations, "", "closed").map(({ id }) => id),
    ["closed"],
  );
});

test("searches titles and previews case-insensitively and combines with status", () => {
  assert.deepEqual(
    filterConversations(conversations, "  TRIP  ", "resumable").map(
      ({ id }) => id,
    ),
    ["active"],
  );
  assert.deepEqual(filterConversations(conversations, "dinner", "resumable"), []);
});
