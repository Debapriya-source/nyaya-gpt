import test from "node:test";
import assert from "node:assert/strict";
import {
  validateMemoryFacts,
  formatUserMemoryForPrompt,
  fetchUserMemoryServer,
} from "../src/lib/user-memory.mjs";

test("validateMemoryFacts keeps durable non-sensitive facts and drops PII", () => {
  const out = validateMemoryFacts([
    { category: "state", content: "Lives in Karnataka" },
    { category: "occupation", content: "Works as a salaried software engineer" },
    { category: "matter", content: "Call me at 9876543210 about Aadhaar 1234 5678 9012" },
    { category: "unknown_cat", content: "Prefers answers in Hindi" },
    { category: "state", content: "Lives in Karnataka" }, // duplicate
    { category: "context", content: "ok" }, // too short
  ]);
  assert.equal(out.length, 3);
  assert.equal(out[0].category, "state");
  assert.equal(out[0].content, "Lives in Karnataka");
  assert.equal(out[1].category, "occupation");
  assert.equal(out[2].category, "context");
  assert.equal(out[2].content, "Prefers answers in Hindi");
});

test("formatUserMemoryForPrompt formats compact list and returns empty when none", () => {
  assert.equal(formatUserMemoryForPrompt([]), "");
  const block = formatUserMemoryForPrompt([
    { category: "state", content: "Lives in Maharashtra" },
    { category: "matter", content: "Ongoing landlord deposit dispute" },
  ]);
  assert.match(block, /Background remembered/);
  assert.match(block, /- \[state\] Lives in Maharashtra/);
  assert.match(block, /- \[matter\] Ongoing landlord deposit dispute/);
});

test("fetchUserMemoryServer respects memory_enabled=false and returns rows when enabled", async () => {
  const disabled = await fetchUserMemoryServer("fake.jwt.token", {
    fetchImpl: async (url) => ({
      ok: true,
      json: async () => (url.includes("/profiles") ? [{ memory_enabled: false }] : [{ id: "1", category: "state", content: "Delhi" }]),
    }),
  });
  assert.deepEqual(disabled, []);

  const enabled = await fetchUserMemoryServer("fake.jwt.token", {
    fetchImpl: async (url) => ({
      ok: true,
      json: async () => (url.includes("/profiles") ? [{ memory_enabled: true }] : [{ id: "1", category: "state", content: "Delhi" }]),
    }),
  });
  assert.equal(enabled.length, 1);
  assert.equal(enabled[0].content, "Delhi");
});
