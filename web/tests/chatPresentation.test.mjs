import assert from "node:assert/strict";
import test from "node:test";

import {
  linkSourceCitations,
  providerLabel,
} from "../src/chatPresentation.ts";

test("labels both GLM and DeepSeek authors consistently", () => {
  assert.equal(providerLabel("z.ai", "glm-5.2"), "GLM · glm-5.2");
  assert.equal(
    providerLabel("deepseek", "deepseek-v4-flash"),
    "DeepSeek · deepseek-v4-flash",
  );
  assert.equal(providerLabel(null, "unknown-model"), "unknown-model");
});

test("links provider references only to safe stored source URLs", () => {
  const linked = linkSourceCitations("Supported by [ref_1].", [
    { reference: "ref_1", url: "https://example.com/source" },
  ]);
  assert.equal(
    linked,
    "Supported by [ref_1](https://example.com/source).",
  );
  assert.equal(
    linkSourceCitations("Do not link [ref_2].", [
      { reference: "ref_2", url: "javascript:alert(1)" },
    ]),
    "Do not link [ref_2].",
  );
});
