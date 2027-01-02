import test from "node:test";
import assert from "node:assert/strict";
import { validateImagePayload } from "../src/lib/image-upload.mjs";
import { GOV_WHITELIST_DOMAINS, isWhitelistedUrl } from "../src/lib/gov-whitelist.mjs";

const TINY_JPEG = "data:image/jpeg;base64," + "A".repeat(120);

test("validateImagePayload accepts valid JPEG/PNG/WebP data URLs and rejects invalid ones", () => {
  assert.equal(validateImagePayload(null).ok, true);
  const ok = validateImagePayload(TINY_JPEG);
  assert.equal(ok.ok, true);
  assert.equal(ok.image.mimeType, "image/jpeg");

  assert.equal(validateImagePayload("https://evil.example/a.jpg").ok, false);
  assert.equal(validateImagePayload("data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=").ok, false);
  const huge = "data:image/jpeg;base64," + "A".repeat(6_000_000);
  assert.equal(validateImagePayload(huge).ok, false);
});

test("IRDAI and policyholder official domains are whitelisted", () => {
  assert.ok(GOV_WHITELIST_DOMAINS.includes("irdai.gov.in"));
  assert.ok(GOV_WHITELIST_DOMAINS.includes("policyholder.gov.in"));
  assert.equal(isWhitelistedUrl("https://irdai.gov.in/document-detail?documentId=1"), true);
  assert.equal(isWhitelistedUrl("https://policyholder.gov.in/motor-insurance"), true);
  assert.equal(isWhitelistedUrl("https://fake-irdai.com/claim"), false);
});

test("/api/answer enforces 5/hr image rate limit and refuses text-only Groq fallback without GROQ_VISION_MODEL", async () => {
  const envBackup = {
    NYAYA_ACCESS_CODE: process.env.NYAYA_ACCESS_CODE,
    LLM_BASE_URL: process.env.LLM_BASE_URL,
    GROQ_API_KEY: process.env.GROQ_API_KEY,
    GROQ_VISION_MODEL: process.env.GROQ_VISION_MODEL,
  };
  process.env.NYAYA_ACCESS_CODE = "test-access-code-1234567890";
  process.env.LLM_BASE_URL = "https://api.groq.com/openai/v1";
  process.env.GROQ_API_KEY = "gsk_test_only";
  delete process.env.GROQ_VISION_MODEL;

  const { POST, resetImageRateLimit } = await import("../src/app/api/answer/route.js");
  resetImageRateLimit();

  try {
    const makeReq = () =>
      new Request("https://nyayagpt.debapriyadas.com/api/answer", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer " + process.env.NYAYA_ACCESS_CODE,
          "X-Has-Image": "1",
          "X-Forwarded-For": "203.0.113.77",
        },
        body: JSON.stringify({
          question: "Is this car dent covered by own damage motor insurance?",
          image: TINY_JPEG,
        }),
      });

    // First 5 requests hit the vision-unavailable guard (no GROQ_VISION_MODEL configured)
    for (let i = 0; i < 5; i++) {
      const res = await POST(makeReq());
      const text = await res.text();
      assert.match(text, /vision-unavailable/);
    }
    // 6th request within the hour hits 429 image-rate-limit
    const res6 = await POST(makeReq());
    assert.equal(res6.status, 429);
    const text6 = await res6.text();
    assert.match(text6, /image-rate-limit/);
  } finally {
    resetImageRateLimit();
    for (const [k, v] of Object.entries(envBackup)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
});
