import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/answer/route.js";
import { normalizeHistory, historyFromTurns, retrievalQuery } from "../src/lib/memory.mjs";
import { searchLaws } from "../src/lib/lawsearch.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;

const USER_TOKEN = "aaa.bbb.ccc";
let ip = 0;
function post(body, headers = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      origin: "https://nyayagpt.debapriyadas.com",
      "x-forwarded-for": "10.1.0." + ++ip,
      ...headers,
    },
    body: JSON.stringify(body),
  });
}

function sse(text) {
  const chunks = [
    { choices: [{ delta: { content: text } }] },
    { choices: [{ delta: {}, finish_reason: "stop" }] },
  ];
  return new Response(chunks.map((c) => "data: " + JSON.stringify(c) + "\n\n").join("") + "data: [DONE]\n\n", {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

// Mocks Supabase /auth/v1/user and the LLM provider; records provider requests.
function mockFetch({ validToken = USER_TOKEN } = {}) {
  const calls = { provider: [], auth: 0 };
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    url = String(url);
    if (url.includes("/auth/v1/user")) {
      calls.auth++;
      const auth = init.headers?.Authorization || "";
      return auth === "Bearer " + validToken
        ? Response.json({ id: "user-1", email: "u@example.invalid" })
        : Response.json({ message: "invalid" }, { status: 401 });
    }
    if (url.includes("/chat/completions")) {
      calls.provider.push(JSON.parse(init.body));
      return sse("A second theft conviction is punished more severely under BNS s.303.");
    }
    throw Error("unexpected fetch " + url);
  };
  return { calls, restore: () => (globalThis.fetch = original) };
}

async function events(res) {
  return (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
}

const theftHistory = [
  { question: "What is the punishment for theft?", answer: "Theft is punished under BNS s.303." },
];

test("history is ignored without a Supabase token (guest)", async () => {
  const m = mockFetch();
  try {
    const res = await POST(post({ question: "what about a second offence?", history: theftHistory }));
    const out = await events(res);
    assert.equal(m.calls.auth, 0);
    const cited = out.find((e) => e.type === "meta")?.citations?.map((c) => c.id) || [];
    assert.ok(!cited.includes("BNS:303"), "guest follow-up must not use history: " + cited);
    for (const p of m.calls.provider) {
      assert.ok(!p.messages.some((x) => x.role === "assistant"));
      assert.ok(!JSON.stringify(p.messages).includes("punishment for theft"));
    }
  } finally {
    m.restore();
  }
});

test("history is ignored when the Supabase token is invalid", async () => {
  const m = mockFetch();
  try {
    const res = await POST(
      post(
        { question: "what about a second offence?", history: theftHistory },
        { "x-supabase-authorization": "Bearer bad.tok.en" },
      ),
    );
    assert.equal(res.status, 200);
    await events(res);
    assert.equal(m.calls.auth, 1);
    const p = m.calls.provider[0];
    if (p) assert.ok(!p.messages.some((x) => x.role === "assistant"));
  } finally {
    m.restore();
  }
});

test("a verified signed-in user gets follow-up retrieval and prior turns", async () => {
  const m = mockFetch();
  try {
    const res = await POST(
      post(
        { question: "what about a second offence?", history: theftHistory },
        { "x-supabase-authorization": "Bearer " + USER_TOKEN },
      ),
    );
    assert.equal(res.status, 200);
    const out = await events(res);
    assert.equal(m.calls.auth, 1);
    const meta = out.find((e) => e.type === "meta");
    assert.ok(meta, JSON.stringify(out));
    assert.equal(meta.citations[0].id, "BNS:303");
    const p = m.calls.provider[0];
    const roles = p.messages.map((x) => x.role);
    assert.deepEqual(roles, ["system", "user", "assistant", "user"]);
    assert.match(p.messages[1].content, /punishment for theft/);
    assert.match(p.messages[3].content, /second offence/);
  } finally {
    m.restore();
  }
});

test("a Supabase token in Authorization is not treated as a wrong access code", async () => {
  const m = mockFetch();
  try {
    const res = await POST(
      post(
        { question: "what about a second offence?", history: theftHistory },
        { authorization: "Bearer " + USER_TOKEN },
      ),
    );
    assert.equal(res.status, 200);
    const out = await events(res);
    assert.equal(out.find((e) => e.type === "meta")?.citations?.[0]?.id, "BNS:303");
    const wrong = await POST(post({ question: "theft" }, { authorization: "Bearer wrong-code" }));
    assert.equal(wrong.status, 403);
  } finally {
    m.restore();
  }
});

test("memory keeps guards: danger follow-ups are still refused", async () => {
  const m = mockFetch();
  try {
    const res = await POST(
      post(
        { question: "I am in danger", history: theftHistory },
        { "x-supabase-authorization": "Bearer " + USER_TOKEN },
      ),
    );
    const out = await events(res);
    assert.equal(out[0].type, "refuse");
    assert.equal(m.calls.provider.length, 0);
  } finally {
    m.restore();
  }
});

test("history normalisation caps turns and characters", () => {
  const many = Array.from({ length: 10 }, (_, i) => ({ question: "q" + i, answer: "a" + i }));
  const n = normalizeHistory(many);
  assert.equal(n.length, 6);
  assert.equal(n[0].question, "q4");
  const big = Array.from({ length: 6 }, (_, i) => ({ question: "q" + i, answer: "x".repeat(1100) }));
  const capped = normalizeHistory(big);
  assert.ok(capped.reduce((s, t) => s + t.question.length + t.answer.length, 0) <= 4000);
  assert.deepEqual(normalizeHistory("nope"), []);
  assert.deepEqual(normalizeHistory(["old style"]), [{ question: "old style", answer: "" }]);
  const turns = historyFromTurns([{ question: "theft?", generated: { answer: "BNS s.303" } }]);
  assert.deepEqual(turns, [{ question: "theft?", answer: "BNS s.303" }]);
});

test("follow-up retrieval query uses earlier questions only for follow-ups", () => {
  const h = [{ question: "What is the punishment for theft?", answer: "" }];
  assert.equal(retrievalQuery("What is Article 21?", h), "What is Article 21?");
  const q = retrievalQuery("what about a second offence?", h);
  assert.match(q, /theft/);
  assert.equal(searchLaws(q, 4).ids[0], "BNS:303");
});
