import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/answer/route.js";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
delete process.env.GROQ_MODEL;

let ip = 0;
function post(body, { code = CODE, headers = {}, raw } = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + code,
      "x-forwarded-for": "10.0.0." + ++ip,
      ...headers,
    },
    body: raw ?? JSON.stringify(body),
  });
}
const groq = (content, ok = true) => async () =>
  new Response(JSON.stringify({ choices: [{ message: { content } }] }), {
    status: ok ? 200 : 500,
  });

test("refuses when retrieval finds no BNS sections, without calling Groq", async () => {
  const original = globalThis.fetch;
  let called = false;
  globalThis.fetch = async () => {
    called = true;
    throw Error("unexpected");
  };
  try {
    for (const question of [
      "What is the capital of France?",
      "online UPI fraud",
      "I am in danger",
      "Explain Article 21",
    ]) {
      const res = await POST(post({ question }));
      assert.equal(res.status, 200);
      assert.deepEqual(await res.json(), { mode: "refuse" });
    }
    assert.equal(called, false);
  } finally {
    globalThis.fetch = original;
  }
});

test("answers from retrieved sections and drops citations that were not retrieved", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = { url, body: JSON.parse(init.body), auth: init.headers.Authorization };
    return groq(
      "Theft means dishonestly moving movable property without consent (BNS s.303). See also BNS s.420 and section 999.",
    )();
  };
  try {
    const res = await POST(
      post({ question: "What is theft? Contact me at person@example.com or 98765 43210" }),
    );
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.mode, "answer");
    assert.match(data.answer, /BNS s\.303/);
    assert.deepEqual(data.citations.map((c) => c.id), ["303"]);
    assert.equal(data.citations[0].title, "Theft");
    assert.match(data.citations[0].url, /#303$/);
    assert.match(data.citations[0].excerpt, /^303\. \(1\) Whoever, intending to take dishonestly/);
    assert.equal(sent.url, "https://api.groq.com/openai/v1/chat/completions");
    assert.equal(sent.body.model, "llama-3.1-8b-instant");
    assert.ok(sent.body.temperature <= 0.3);
    assert.match(sent.body.messages[0].content, /BNS s\.303 \(Theft\)/);
    assert.match(sent.body.messages[0].content, /not legal advice/);
    assert.doesNotMatch(sent.body.messages[1].content, /person@example\.com|98765/);
  } finally {
    globalThis.fetch = original;
  }
});

test("falls back to retrieved sections when the model cites none of them", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = groq("Cheating involves deceiving someone to deliver property.");
  try {
    const data = await (await POST(post({ question: "cheating" }))).json();
    assert.equal(data.mode, "answer");
    assert.deepEqual(data.citations.map((c) => c.id), ["318", "319"]);
  } finally {
    globalThis.fetch = original;
  }
});

test("returns fallback when Groq fails", async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = groq("", false);
    let res = await POST(post({ question: "What is theft?" }));
    assert.equal(res.status, 503);
    assert.deepEqual(await res.json(), { mode: "fallback" });
    globalThis.fetch = async () => {
      throw Error("network");
    };
    res = await POST(post({ question: "What is theft?" }));
    assert.equal(res.status, 503);
    assert.deepEqual(await res.json(), { mode: "fallback" });
  } finally {
    globalThis.fetch = original;
  }
});

test("checks the access code, configuration and body size", async () => {
  let res = await POST(post({ question: "What is theft?" }, { code: "wrong-code" }));
  assert.equal(res.status, 403);

  res = await POST(post(null, { raw: "not json" }));
  assert.equal(res.status, 400);

  res = await POST(post({ question: "" }));
  assert.equal(res.status, 400);

  // No content-length header is trusted: the streamed body itself is limited.
  res = await POST(post(null, { raw: JSON.stringify({ question: "x".repeat(9000) }) }));
  assert.equal(res.status, 413);

  const saved = process.env.NYAYA_ACCESS_CODE;
  process.env.NYAYA_ACCESS_CODE = "short";
  res = await POST(post({ question: "What is theft?" }, { code: "short" }));
  assert.equal(res.status, 503);
  assert.deepEqual(await res.json(), { mode: "fallback" });
  process.env.NYAYA_ACCESS_CODE = saved;
});

test("rate limits repeated requests from one address", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = groq("Theft is defined in BNS s.303.");
  try {
    const headers = { "x-forwarded-for": "10.9.9.9" };
    let last;
    for (let i = 0; i < 11; i++)
      last = await POST(post({ question: "What is theft?" }, { headers }));
    assert.equal(last.status, 429);
    assert.deepEqual(await last.json(), { mode: "fallback" });
  } finally {
    globalThis.fetch = original;
  }
});
