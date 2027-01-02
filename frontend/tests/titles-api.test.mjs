import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/prepare/route.js";

process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = "pilot-access-code-for-tests";
delete process.env.LLM_API_KEY;
delete process.env.LLM_MODEL;
delete process.env.LLM_BASE_URL;
delete process.env.GROQ_MODEL;

let ip = 0;
async function call(extra, output, status = 200) {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    assert.match(String(url), /chat\/completions/);
    sent = JSON.parse(init.body);
    if (status !== 200) return new Response("error", { status });
    return Response.json({ choices: [{ message: { content: JSON.stringify(output) } }] });
  };
  try {
    const res = await POST(new Request("http://localhost/api/prepare", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        origin: "https://nyayagpt.debapriyadas.com",
        "x-forwarded-for": "10.30.0." + ++ip,
      },
      body: JSON.stringify({
        key: "other",
        turns: [{ question: "An item is missing from my Amazon parcel. Contact person@example.com", answer: "Keep the order details." }],
        ...extra,
      }),
    }));
    return { status: res.status, body: await res.json(), sent };
  } finally {
    globalThis.fetch = original;
  }
}

const preparation = {
  steps: ["Save the order confirmation", "Photograph the delivered parcel", "Keep messages with the seller"],
  summary: ["An item is missing from a parcel.", "Open question: When was it delivered?"],
};

test("preparation returns an AI title when requested", async () => {
  const r = await call({ includeTitle: true }, { ...preparation, title: "Missing item from Amazon order" });
  assert.equal(r.body.fallback, false);
  assert.equal(r.body.title, "Missing item from Amazon order");
  assert.ok(r.sent.response_format.json_schema.schema.required.includes("title"));
  assert.doesNotMatch(JSON.stringify(r.sent.messages), /person@example.com/);
});

test("title-only request generates a title for an existing matter", async () => {
  const r = await call({ titleOnly: true }, { title: "Missing item from Amazon order" });
  assert.deepEqual(r.body, { fallback: false, titleOnly: true, title: "Missing item from Amazon order" });
  assert.deepEqual(r.sent.response_format.json_schema.schema.required, ["title"]);
});

test("invalid or failed titles do not discard otherwise valid preparation", async () => {
  const invalid = await call({ includeTitle: true }, { ...preparation, title: "Parcel" });
  assert.equal(invalid.body.fallback, false);
  assert.equal(invalid.body.title, undefined);
  assert.equal(invalid.body.steps.length, 3);
  const failed = await call({ titleOnly: true }, {}, 429);
  assert.equal(failed.body.fallback, true);
  const partial = await call({ includeTitle: true }, { title: "Missing item from Amazon order" });
  assert.equal(partial.body.fallback, true);
  assert.equal(partial.body.title, "Missing item from Amazon order");
});

test("existing preparation requests remain compatible", async () => {
  const r = await call({}, preparation);
  assert.deepEqual(r.body, { fallback: false, ...preparation });
  assert.ok(!r.sent.response_format.json_schema.schema.required.includes("title"));
});
