import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_PAGE,
  LAST_PAGE_STORAGE_KEY,
  readLastPage,
  writeLastPage,
} from "../src/navigationState.ts";

function memoryStorage(initialValue = null) {
  let value = initialValue;
  return {
    getItem(key) {
      assert.equal(key, LAST_PAGE_STORAGE_KEY);
      return value;
    },
    setItem(key, nextValue) {
      assert.equal(key, LAST_PAGE_STORAGE_KEY);
      value = nextValue;
    },
    value() {
      return value;
    },
  };
}

test("restores the last valid page", () => {
  assert.equal(readLastPage(memoryStorage("memory")), "memory");
  assert.equal(readLastPage(memoryStorage("background")), "background");
});

test("falls back when the saved page is absent or stale", () => {
  assert.equal(readLastPage(memoryStorage()), DEFAULT_PAGE);
  assert.equal(readLastPage(memoryStorage("voice")), DEFAULT_PAGE);
  assert.equal(readLastPage(memoryStorage("removed-page")), DEFAULT_PAGE);
});

test("persists page changes", () => {
  const storage = memoryStorage();
  writeLastPage("background", storage);
  assert.equal(storage.value(), "background");
});

test("keeps navigation usable when browser storage throws", () => {
  const blockedStorage = {
    getItem() {
      throw new Error("blocked");
    },
    setItem() {
      throw new Error("blocked");
    },
  };

  assert.equal(readLastPage(blockedStorage), DEFAULT_PAGE);
  assert.doesNotThrow(() => writeLastPage("dataset", blockedStorage));
});
