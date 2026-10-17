import assert from "node:assert/strict";
import test from "node:test";

import {
  isNearScrollBottom,
  shouldFollowLatestAfterScroll,
} from "../src/scrollState.ts";

test("follows streamed content only while the reader remains near the bottom", () => {
  assert.equal(
    isNearScrollBottom({
      scrollTop: 968,
      scrollHeight: 1500,
      clientHeight: 500,
    }),
    true,
  );
  assert.equal(
    isNearScrollBottom({
      scrollTop: 800,
      scrollHeight: 1500,
      clientHeight: 500,
    }),
    false,
  );
});

test("an upward scroll immediately releases the reader from bottom-follow mode", () => {
  assert.equal(
    shouldFollowLatestAfterScroll(
      {
        scrollTop: 990,
        scrollHeight: 1500,
        clientHeight: 500,
      },
      1000,
    ),
    false,
  );
});

test("scrolling back to the bottom resumes following", () => {
  assert.equal(
    shouldFollowLatestAfterScroll(
      {
        scrollTop: 1000,
        scrollHeight: 1500,
        clientHeight: 500,
      },
      900,
    ),
    true,
  );
});
