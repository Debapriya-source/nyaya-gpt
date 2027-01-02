import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/answer/route.js";
import { llmConfig, answersConfigured } from "../src/lib/llm.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
delete process.env.GROQ_MODEL;
delete process.env.LLM_API_KEY;
delete process.env.LLM_MODEL;
delete process.env.LLM_BASE_URL;
delete process.env.LLM_SHOW_REASONING;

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

async function events(res) {
  const text = await res.text();
  return text
    .split("\n")
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l));
}

function sse(chunks) {
  const body = chunks.map((c) => "data: " + JSON.stringify(c) + "\n\n").join("") + "data: [DONE]\n\n";
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

const delta = (d) => ({ choices: [{ delta: d }] });

test("refuses when nothing relevant is retrieved, without calling the provider", async () => {
  const original = globalThis.fetch;
  let called = false;
  globalThis.fetch = async () => {
    called = true;
    throw Error("unexpected");
  };
  try {
    for (const question of ["online UPI fraud", "I am in danger"]) {
      const res = await POST(post({ question }));
      assert.equal(res.status, 200);
      const out = await events(res);
      assert.equal(out[0].type, "refuse");
    }
    assert.equal(called, false);
  } finally {
    globalThis.fetch = original;
  }
});

test("streams reasoning and tokens, then filters citations in done", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = { url, body: JSON.parse(init.body), auth: init.headers.Authorization };
    return sse([
      delta({ reasoning: "Look at " }),
      delta({ reasoning_content: "theft." }),
      delta({ content: "Theft means dishonestly moving " }),
      delta({ content: "movable property (BNS s.303). See also BNS s.420." }),
    ]);
  };
  try {
    const res = await POST(
      post({ question: "What is theft? Contact me at person@example.com or 98765 43210" }),
    );
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /ndjson/);
    const out = await events(res);
    assert.equal(out[0].type, "meta");
    assert.ok(out[0].citations.some((c) => c.id === "BNS:303"));
    assert.equal(out[0].citations.find((c) => c.id === "BNS:303").act, "BNS");
    assert.equal(out[0].showReasoning, true);
    assert.deepEqual(
      out.filter((e) => e.type === "reasoning").map((e) => e.text),
      ["Look at ", "theft."],
    );
    assert.equal(
      out.filter((e) => e.type === "token").map((e) => e.text).join(""),
      "Theft means dishonestly moving movable property (BNS s.303). See also BNS s.420.",
    );
    const done = out.at(-1);
    assert.equal(done.type, "done");
    assert.match(done.answer, /BNS s\.303/);
    assert.deepEqual(done.citations.map((c) => c.id), ["BNS:303"]);
    assert.equal(done.citations[0].title, "Theft");
    assert.match(done.citations[0].url, /#303$/);
    assert.equal(sent.url, "https://api.groq.com/openai/v1/chat/completions");
    assert.equal(sent.body.model, "openai/gpt-oss-20b");
    assert.equal(sent.body.stream, true);
    assert.equal(sent.body.reasoning_format, "parsed");
    assert.equal(sent.auth, "Bearer test-key-not-real");
    assert.match(sent.body.messages[0].content, /BNS s\.303 \[Bharatiya Nyaya Sanhita, 2023\] \(Theft\)/);
    assert.match(sent.body.messages[0].content, /Constitution Art\. 21/);
    assert.doesNotMatch(sent.body.messages[1].content, /person@example\.com|98765/);
  } finally {
    globalThis.fetch = original;
  }
});

test("falls back to retrieved provisions when the model cites none of them", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => sse([delta({ content: "Cheating involves deceiving someone." })]);
  try {
    const out = await events(await POST(post({ question: "cheating" })));
    const done = out.at(-1);
    assert.equal(done.type, "done");
    assert.ok(done.citations.length > 0);
    assert.ok(done.citations.every((c) => /^(BNS|BNSS|BSA|CONST):/.test(c.id)));
  } finally {
    globalThis.fetch = original;
  }
});

test("hides reasoning when LLM_SHOW_REASONING is off", async () => {
  const original = globalThis.fetch;
  process.env.LLM_SHOW_REASONING = "0";
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return sse([delta({ reasoning: "secret" }), delta({ content: "Theft is defined in BNS s.303." })]);
  };
  try {
    const out = await events(await POST(post({ question: "What is theft?" })));
    assert.equal(out[0].showReasoning, false);
    assert.equal(out.some((e) => e.type === "reasoning"), false);
    assert.equal(sent.reasoning_format, "hidden");
    assert.equal(out.at(-1).type, "done");
  } finally {
    delete process.env.LLM_SHOW_REASONING;
    globalThis.fetch = original;
  }
});

test("returns fallback when the provider fails", async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response("no", { status: 500 });
    let out = await events(await POST(post({ question: "What is theft?" })));
    assert.equal(out.at(-1).type, "fallback");
    globalThis.fetch = async () => {
      throw Error("network");
    };
    out = await events(await POST(post({ question: "What is theft?" })));
    assert.equal(out.at(-1).type, "fallback");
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

  res = await POST(post(null, { raw: JSON.stringify({ question: "x".repeat(9000) }) }));
  assert.equal(res.status, 413);

  const saved = process.env.NYAYA_ACCESS_CODE;
  process.env.NYAYA_ACCESS_CODE = "short";
  res = await POST(post({ question: "What is theft?" }, { code: "short" }));
  assert.equal(res.status, 503);
  assert.deepEqual(await events(res), [{ type: "fallback" }]);
  process.env.NYAYA_ACCESS_CODE = saved;
});

test("rate limits repeated requests from one address", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => sse([delta({ content: "Theft is defined in BNS s.303." })]);
  try {
    const headers = { "x-forwarded-for": "10.9.9.9" };
    let last;
    for (let i = 0; i < 11; i++)
      last = await POST(post({ question: "What is theft?" }, { headers }));
    assert.equal(last.status, 429);
    assert.deepEqual(await events(last), [{ type: "fallback" }]);
  } finally {
    globalThis.fetch = original;
  }
});

test("provider config falls back from LLM_* to GROQ_* and the default model", () => {
  assert.deepEqual(llmConfig({}), {
    baseURL: "https://api.groq.com/openai/v1",
    apiKey: "",
    model: "openai/gpt-oss-20b",
    showReasoning: true,
    groq: true,
  });
  const groq = llmConfig({ GROQ_API_KEY: "g", GROQ_MODEL: "llama" });
  assert.equal(groq.apiKey, "g");
  assert.equal(groq.model, "llama");
  const llm = llmConfig({
    LLM_API_KEY: "l",
    GROQ_API_KEY: "g",
    LLM_MODEL: "gpt-4o-mini",
    GROQ_MODEL: "llama",
    LLM_BASE_URL: "https://api.openai.com/v1/",
  });
  assert.equal(llm.apiKey, "l");
  assert.equal(llm.model, "gpt-4o-mini");
  assert.equal(llm.baseURL, "https://api.openai.com/v1");
  assert.equal(llm.groq, false);
  assert.equal(llmConfig({ LLM_SHOW_REASONING: "off" }).showReasoning, false);

  assert.equal(answersConfigured({ GROQ_API_KEY: "g", NYAYA_ACCESS_CODE: CODE }), true);
  assert.equal(answersConfigured({ LLM_API_KEY: "l", NYAYA_ACCESS_CODE: CODE }), true);
  assert.equal(
    answersConfigured({ LLM_BASE_URL: "http://localhost:11434/v1", NYAYA_ACCESS_CODE: CODE }),
    true,
  );
  assert.equal(answersConfigured({ NYAYA_ACCESS_CODE: CODE }), false);
  assert.equal(answersConfigured({ LLM_API_KEY: "l", NYAYA_ACCESS_CODE: "short" }), false);
});

function guestPost(body, headers = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-forwarded-for": "10.1.0." + ++ip,
      ...headers,
    },
    body: JSON.stringify(body),
  });
}

test("guest requests need an Origin or Referer from the app itself", async () => {
  const original = globalThis.fetch;
  let called = 0;
  globalThis.fetch = async () => {
    called++;
    return sse([delta({ content: "Theft is defined in BNS s.303." })]);
  };
  try {
    for (const headers of [{}, { origin: "https://evil.example" }, { referer: "https://vercel.app.evil.example/" }]) {
      const res = await POST(guestPost({ question: "What is theft?" }, headers));
      assert.equal(res.status, 403);
    }
    assert.equal(called, 0);
    for (const headers of [
      { origin: "https://nyayagpt.debapriyadas.com" },
      { origin: "https://nyaya-gpt-v3-abc123.vercel.app" },
      { referer: "http://localhost:3000/" },
    ]) {
      const res = await POST(guestPost({ question: "What is theft?" }, headers));
      assert.equal(res.status, 200);
    }
    assert.equal(called, 3);
    // The access-code path does not need an Origin header.
    const res = await POST(post({ question: "What is theft?" }));
    assert.equal(res.status, 200);
  } finally {
    globalThis.fetch = original;
  }
});

test("rejects an over-long question and caps output tokens", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return sse([delta({ content: "Theft is defined in BNS s.303." })]);
  };
  try {
    const res = await POST(post({ question: "theft ".repeat(140) }));
    assert.equal(res.status, 400);
    assert.deepEqual(await events(res), [{ type: "fallback" }]);
    assert.equal(sent, undefined);
    await POST(post({ question: "What is theft?" }));
    assert.ok(sent.max_completion_tokens <= 800);
  } finally {
    globalThis.fetch = original;
  }
});

test("drops the model's trailing disclaimer from the stream and the final answer", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () =>
    sse([
      delta({ content: "Theft is punishable under BNS s.303. " }),
      delta({ content: "\n\nGeneral info" }),
      delta({ content: "rmation only, not" }),
      delta({ content: " legal advice." }),
    ]);
  try {
    const out = await events(await POST(post({ question: "What is theft?" })));
    const streamed = out.filter((e) => e.type === "token").map((e) => e.text).join("");
    assert.doesNotMatch(streamed, /general information only/i);
    assert.match(streamed, /Theft is punishable under BNS s\.303\./);
    assert.equal(out.at(-1).answer, "Theft is punishable under BNS s.303.");
  } finally {
    globalThis.fetch = original;
  }
});

test("delivers reasoning before the provider sends answer tokens, with unbuffered headers", async () => {
  const original = globalThis.fetch;
  const encoder = new TextEncoder();
  let upstream;
  globalThis.fetch = async () =>
    new Response(
      new ReadableStream({
        start(c) {
          upstream = c;
          c.enqueue(encoder.encode("data: " + JSON.stringify(delta({ reasoning: "Look at theft." })) + "\n\n"));
        },
      }),
      { status: 200, headers: { "content-type": "text/event-stream" } },
    );
  try {
    const res = await POST(post({ question: "What is theft?" }));
    assert.match(res.headers.get("content-type"), /^application\/x-ndjson/);
    assert.match(res.headers.get("cache-control"), /no-cache/);
    assert.match(res.headers.get("cache-control"), /no-transform/);
    assert.equal(res.headers.get("x-accel-buffering"), "no");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const next = async () => JSON.parse(decoder.decode((await reader.read()).value).trim());
    assert.equal((await next()).type, "meta");
    assert.deepEqual(await next(), { type: "reasoning", text: "Look at theft." });
    upstream.enqueue(
      encoder.encode(
        "data: " + JSON.stringify(delta({ content: "Theft is covered by BNS s.303." })) + "\n\ndata: [DONE]\n\n",
      ),
    );
    upstream.close();
    assert.equal((await next()).type, "token");
    assert.equal((await next()).type, "done");
    assert.equal((await reader.read()).done, true);
  } finally {
    globalThis.fetch = original;
  }
});
