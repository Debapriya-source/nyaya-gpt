import test from "node:test";
import assert from "node:assert/strict";
import { llmConfig, jsonChat, streamChat } from "../src/lib/llm.mjs";
import { retryingChat } from "../src/lib/answer-retry.mjs";

const CODE = "pilot-access-code-for-tests";
const ENV = {
  LLM_BASE_URL: "https://generativelanguage.googleapis.com/v1beta/openai",
  LLM_API_KEY: "fake-gemini-key",
  LLM_MODEL: "gemini-3.5-flash-lite",
  GEMINI_API_KEY: "fake-gemini-key",
  GROQ_API_KEY: "fake-groq-key",
  GROQ_MODEL: "openai/gpt-oss-20b",
  NYAYA_ACCESS_CODE: CODE,
};
const { POST: answer } = await import("../src/app/api/answer/route.js");
const { POST: prepare } = await import("../src/app/api/prepare/route.js");
const { POST: topic } = await import("../src/app/api/topic/route.js");

function sse(parts) {
  return new Response(
    parts.map((delta) => "data: " + JSON.stringify({ choices: [{ delta }] }) + "\n\n").join("") + "data: [DONE]\n\n",
    { headers: { "content-type": "text/event-stream" } },
  );
}
const messages = [{ role: "system", content: "Answer briefly." }, { role: "user", content: "What is theft?" }];

async function withEnv(env, handler, fn) {
  const original = globalThis.fetch;
  const saved = Object.fromEntries(Object.keys(ENV).map((k) => [k, process.env[k]]));
  const log = console.info;
  const warn = console.warn;
  const logs = [];
  const calls = [];
  Object.assign(process.env, ENV, env);
  for (const [k, v] of Object.entries(process.env)) if (v === undefined) delete process.env[k];
  for (const [k, v] of Object.entries(env)) if (v === null) delete process.env[k];
  console.info = (...a) => logs.push(a.join(" "));
  console.warn = (...a) => logs.push(a.join(" "));
  globalThis.fetch = async (url, init) => {
    url = String(url);
    if (!url.includes("/chat/completions")) return Response.json([]);
    const body = JSON.parse(init.body);
    const provider = url.includes("generativelanguage.googleapis.com") ? "gemini" : "groq";
    calls.push({ provider, body, auth: init.headers.Authorization });
    return handler(provider, body, init, calls.length);
  };
  try {
    return await fn({ calls, logs, config: llmConfig() });
  } finally {
    globalThis.fetch = original;
    console.info = log;
    console.warn = warn;
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
}
async function collect(iterator) {
  const out = [];
  for await (const p of iterator) out.push(p);
  return out;
}
function success(body) {
  if (body.stream) return sse([{ content: "Fallback or primary answer." }]);
  if (!body.response_format) return Response.json({ choices: [{ message: { content: "theft" } }] });
  return Response.json({ choices: [{ message: { content: JSON.stringify({
    title: "Missing Amazon parcel item",
    steps: ["Keep the order receipt.", "Save messages from the seller.", "Write down the delivery date."],
    summary: ["The user received an incomplete order.", "Open question: When was the order delivered?"],
  }) } }] });
}

test("Gemini is primary and Groq fallback uses separate credentials in both directions", () => {
  const c = llmConfig(ENV);
  assert.equal(c.gemini, true);
  assert.equal(c.apiKey, "fake-gemini-key");
  assert.equal(c.fallback.groq, true);
  assert.equal(c.fallback.apiKey, "fake-groq-key");
  const missing = { ...ENV };
  delete missing.LLM_API_KEY;
  delete missing.GEMINI_API_KEY;
  assert.equal(llmConfig(missing).apiKey, "");
  const reverse = llmConfig({ GROQ_API_KEY: "g", GEMINI_API_KEY: "m" });
  assert.equal(reverse.groq, true);
  assert.equal(reverse.fallback.gemini, true);
});

test("streaming fails over once for rate limits, server errors, bad keys and empty answers", async () => {
  for (const failure of [429, 500, 503, 400, 401, "empty"]) {
    await withEnv({}, (provider, body) => {
      if (provider === "groq") return success(body);
      if (failure === "empty") return sse([]);
      return new Response("failed", { status: failure });
    }, async ({ calls, logs, config }) => {
      const out = await collect(retryingChat({ config }).stream(messages));
      assert.deepEqual(calls.map((c) => c.provider), ["gemini", "groq"], String(failure));
      assert.equal(calls[0].auth, "Bearer fake-gemini-key");
      assert.equal(calls[1].auth, "Bearer fake-groq-key");
      assert.equal(out.map((p) => p.text || "").join(""), "Fallback or primary answer.");
      assert.ok(logs.some((l) => l.includes('"provider":"groq"') && l.includes('"answered":true')));
      assert.doesNotMatch(logs.join("\n"), /fake-gemini-key|fake-groq-key/);
    });
  }
});

test("streaming timeout fails over and works in reverse from Groq to Gemini", async () => {
  await withEnv({}, (provider, body, init) => {
    if (provider === "groq") return success(body);
    return new Promise((_, reject) => {
      const timer = setTimeout(() => reject(Error("test did not abort")), 1000);
      init.signal.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(init.signal.reason);
      });
    });
  }, async ({ calls, config }) => {
    config.primaryTimeoutMs = 15;
    const out = await collect(retryingChat({ config }).stream(messages));
    assert.deepEqual(calls.map((c) => c.provider), ["gemini", "groq"]);
    assert.ok(out.some((p) => p.type === "token"));
  });

  await withEnv({ LLM_BASE_URL: null, LLM_API_KEY: null, LLM_MODEL: null },
    (provider, body) => provider === "groq" ? new Response("", { status: 429 }) : success(body),
    async ({ calls, config }) => {
      await collect(retryingChat({ config }).stream(messages));
      assert.deepEqual(calls.map((c) => c.provider), ["groq", "gemini"]);
    });
});

test("both providers failing stops after two calls and user cancellation does not fail over", async () => {
  await withEnv({}, () => new Response("", { status: 503 }), async ({ calls, config }) => {
    await assert.rejects(collect(retryingChat({ config }).stream(messages)));
    assert.deepEqual(calls.map((c) => c.provider), ["gemini", "groq"]);
  });
  await withEnv({}, () => new Response("", { status: 503 }), async ({ calls, config }) => {
    await assert.rejects(jsonChat({ system: "Return JSON", data: {}, config }));
    assert.equal(calls.length, 2);
  });
  const controller = new AbortController();
  await withEnv({}, () => {
    controller.abort();
    throw controller.signal.reason;
  }, async ({ calls, config }) => {
    await assert.rejects(collect(retryingChat({ config, signal: controller.signal }).stream(messages)));
    assert.equal(calls.length, 1);
  });
});

test("Gemini planning notes are hidden even when thought tags are split across chunks", async () => {
  await withEnv({}, () => sse([
    { reasoning: "Separate planning note" },
    { content: "<thou" },
    { content: "ght>Private planning note</tho" },
    { content: "ught>The final answer." },
    { content: " Revenue < 5 is possible." },
  ]), async ({ config }) => {
    const out = await collect(streamChat({ messages, config }));
    assert.deepEqual(out.map((p) => p.type), out.map(() => "token"));
    assert.equal(out.map((p) => p.text).join(""), "The final answer. Revenue < 5 is possible.");
  });
});

let ip = 0;
function post(path, body) {
  return new Request("http://localhost/api/" + path, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + CODE,
      "x-forwarded-for": "10.29.0." + ++ip,
    },
    body: JSON.stringify(body),
  });
}

test("answer, topic, preparation and title routes all fail over to Groq", async () => {
  const requests = [
    ["answer", answer, { question: "Which schemes can I get?" }],
    ["topic", topic, { question: "My phone was stolen" }],
    ["prepare", prepare, { turns: [{ question: "An item is missing from my order" }] }],
    ["prepare", prepare, { titleOnly: true, turns: [{ question: "An item is missing from my Amazon order" }] }],
  ];
  for (const [path, route, body] of requests) {
    await withEnv({}, (provider, sent) => provider === "gemini"
      ? new Response("", { status: 429 })
      : success(sent), async ({ calls }) => {
      const res = await route(post(path, body));
      const text = await res.text();
      assert.equal(res.status, 200, path + ": " + text);
      assert.deepEqual(calls.map((c) => c.provider), ["gemini", "groq"], path + ": " + text);
      if (path === "answer") assert.match(text, /"type":"done"/);
      else assert.doesNotMatch(text, /"fallback":true/);
    });
  }
});
