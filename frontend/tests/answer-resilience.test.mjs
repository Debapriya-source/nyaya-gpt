import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/answer/route.js";
import { fitAnswerPayload } from "../src/lib/memory.mjs";
import { buildBraveQuery, clearGovSearchCache } from "../src/lib/gov-search.mjs";
import { isConsumerDeliveryDispute } from "../src/lib/consumer-delivery.mjs";

const TOKEN = "aaa.bbb.ccc";
const parcel =
  "I got a missing product in my parcel and amazon denied for any help saying that from there side the package was sent tamperproof. What should I do";
const history = [
  { question: "What is the punishment for theft?", answer: "Previous answer about theft under BNS s.303." },
];
let ip = 0;

function sse(texts, error = false) {
  let body = texts.map((content) => "data: " + JSON.stringify({ choices: [{ delta: { content } }] }) + "\n\n").join("");
  if (error) body += "data: " + JSON.stringify({ error: { message: "private provider details" } }) + "\n\n";
  else body += "data: [DONE]\n\n";
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

async function run(responses, { question = "what about a second offence?", body = {}, search = false } = {}) {
  const keys = ["GROQ_API_KEY", "NYAYA_ACCESS_CODE", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "GROQ_MODEL", "GOV_SEARCH_PROVIDER", "BRAVE_API_KEY", "TAVILY_API_KEY"];
  const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
  for (const k of keys) delete process.env[k];
  process.env.GROQ_API_KEY = "test-key-not-real";
  process.env.NYAYA_ACCESS_CODE = "pilot-access-code-for-tests";
  if (search) Object.assign(process.env, { GOV_SEARCH_PROVIDER: "brave", BRAVE_API_KEY: "test-brave" });
  clearGovSearchCache();
  const original = globalThis.fetch;
  const originalWarn = console.warn;
  const calls = [];
  const logs = [];
  console.warn = (...args) => logs.push(args.join(" "));
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u.includes("/auth/v1/user")) return Response.json({ id: "user-1" });
    if (u.includes("/chat/completions")) {
      calls.push(JSON.parse(init.body));
      const response = responses[Math.min(calls.length - 1, responses.length - 1)];
      return typeof response === "function" ? response() : response.clone();
    }
    if (u.includes("/rest/v1/rpc/lookup_law_section")) {
      const req = JSON.parse(init.body);
      const consumer = /consumer/i.test(req.p_act_query);
      const act = consumer ? "Consumer Protection Act, 2019" : "Sale of Goods Act, 1930";
      return Response.json([{
        id: (consumer ? "IC:2019-35:" : "IC:1930-3:") + req.p_section,
        act_name: act,
        section_number: req.p_section,
        title: "Consumer delivery provision " + req.p_section,
        text: "A consumer may complain about goods sold or delivered. " + req.p_section,
        url: "https://indiacode.gov.in/",
      }]);
    }
    return new Response("", { status: 404 });
  };
  try {
    const res = await POST(new Request("http://localhost/api/answer", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        origin: "https://nyayagpt.debapriyadas.com",
        "x-supabase-authorization": "Bearer " + TOKEN,
        "x-forwarded-for": "10.20.0." + ++ip,
      },
      body: JSON.stringify({ question, history, ...body }),
    }));
    const out = (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
    return { out, calls, logs };
  } finally {
    globalThis.fetch = original;
    console.warn = originalWarn;
    clearGovSearchCache();
    for (const k of keys) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  }
}

for (const status of [400, 413, 429, 500, 503]) {
  test("signed-in answer retries once with less history after provider " + status, async () => {
    const { out, calls, logs } = await run([
      () => new Response("private provider details", { status }),
      () => sse(["Theft is defined in BNS s.303."]),
    ]);
    assert.equal(calls.length, 2);
    assert.ok(calls[0].messages.some((m) => m.role === "assistant"));
    assert.ok(!calls[1].messages.some((m) => m.role === "assistant"));
    assert.ok(calls[1].messages.length < calls[0].messages.length);
    if (status === 400 || status === 413) assert.equal(calls[1].messages.length, 2);
    assert.equal(out.at(-1).type, "done");
    assert.match(logs.join("\n"), new RegExp("provider_" + status));
    assert.match(logs.join("\n"), /"retry":true/);
  });
}

test("persistent provider failure falls back after one retry and logs no private content", async () => {
  const { out, calls, logs } = await run([() => new Response("private provider details", { status: 500 })]);
  assert.equal(calls.length, 2);
  assert.equal(out.at(-1).type, "fallback");
  const text = logs.join("\n");
  assert.match(text, /generation_fallback/);
  assert.doesNotMatch(text, /private provider details|aaa\.bbb\.ccc|second offence|Previous answer/);
});

test("provider stream error resets a partial answer before retrying", async () => {
  const { out, calls } = await run([
    () => sse(["Partial answer"], true),
    () => sse(["Theft is defined in BNS s.303."]),
  ]);
  assert.equal(calls.length, 2);
  assert.ok(out.some((e) => e.type === "reset"));
  assert.equal(out.at(-1).type, "done");
  assert.equal(out.at(-1).answer, "Theft is defined in BNS s.303.");
});

test("empty model output is retried", async () => {
  const { out, calls, logs } = await run([
    () => sse([]),
    () => sse(["Theft is defined in BNS s.303."]),
  ]);
  assert.equal(calls.length, 2);
  assert.equal(out.at(-1).type, "done");
  assert.match(logs.join("\n"), /empty_answer/);
});

test("a search marker without an answer retries when no web results are available", async () => {
  const { out, calls } = await run([
    () => sse(["[[SEARCH]]"]),
    () => sse(["Theft is defined in BNS s.303."]),
  ], { search: true });
  assert.equal(calls.length, 2);
  assert.equal(out.at(-1).type, "done");
  assert.doesNotMatch(out.at(-1).answer, /SEARCH/);
});

test("re-asking the missing parcel question uses consumer law and a fresh prompt", async () => {
  const { out, calls } = await run([
    () => sse(["You can file a consumer complaint (Consumer Protection Act, 2019, s.35)."]),
  ], {
    question: parcel,
    body: { history: [{ question: parcel, answer: "I’m sorry, but none of the supplied Indian legal provisions address this situation." }] },
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].messages.length, 2);
  assert.match(calls[0].messages[0].content, /Consumer Protection Act, 2019/);
  assert.equal(out.at(-1).type, "done");
  assert.equal(out.at(-1).citations[0].id, "IC:2019-35:35");
  assert.match(buildBraveQuery(parcel), /consumerhelpline\.gov\.in/);
});

test("consumer delivery detection excludes customs and criminal cases", () => {
  assert.equal(isConsumerDeliveryDispute(parcel), true);
  assert.equal(isConsumerDeliveryDispute("My imported parcel is missing and customs has it"), false);
  assert.equal(isConsumerDeliveryDispute("Someone stole my Amazon package, what is the theft punishment?"), false);
  assert.equal(isConsumerDeliveryDispute("What is theft?"), false);
});

test("scheme answers also retry provider errors", async () => {
  const { out, calls } = await run([
    () => new Response("", { status: 413 }),
    () => sse(["See the official scheme page."]),
  ], {
    question: "Am I eligible?",
    body: { scheme: { id: "bharsha", profile: {} }, history: [{ question: "What is this scheme?", answer: "A welfare scheme." }] },
  });
  assert.equal(calls.length, 2);
  assert.equal(calls[1].messages.length, 2);
  assert.equal(out.at(-1).type, "done");
});

test("large non-Latin history is trimmed to fit the request body limit", () => {
  const payload = {
    question: "What should I do?",
    history: [
      { question: "चोरी", answer: "क".repeat(1200) },
      { question: "फिर क्या", answer: "ख".repeat(1200) },
      { question: "अब क्या", answer: "ग".repeat(1200) },
    ],
  };
  const body = fitAnswerPayload(payload);
  assert.ok(Buffer.byteLength(body) <= 8192);
  const parsed = JSON.parse(body);
  assert.equal(parsed.question, payload.question);
  assert.equal(parsed.history.at(-1).question, "अब क्या");
  const small = { question: "What is theft?", history };
  assert.equal(fitAnswerPayload(small), JSON.stringify(small));
});
