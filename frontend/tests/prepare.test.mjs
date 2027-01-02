import test from "node:test";
import assert from "node:assert/strict";
import { POST } from "../src/app/api/prepare/route.js";
import { appendTurn } from "../src/lib/chat.mjs";
import { prepare } from "../src/lib/guide.mjs";
import {
  addStep, editStep, removeStep, toggleStep, mergePreparation,
  fallbackPreparation, preparationPayload, needsPreparation, validatePreparation,
} from "../src/lib/prepare.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
process.env.LLM_MODEL = "test-model";

let ip = 0;
function post(body, { headers = {}, raw } = {}) {
  return new Request("http://localhost/api/prepare", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      origin: "https://nyayagpt.debapriyadas.com",
      "x-forwarded-for": "10.1.0." + ++ip,
      ...headers,
    },
    body: raw ?? JSON.stringify(body),
  });
}

const generated = {
  steps: [
    "Search for the startup name on ipindia.gov.in",
    "Save dated screenshots of the copied brand",
    "Collect records of when you first used the name",
    "Contact NALSA on 15100 for legal aid",
  ],
  summary: [
    "The user says another business copied their startup name.",
    "Unknown whether the startup name is registered.",
  ],
};

function matter(q = "Startup name stolen", key = "theft") {
  return appendTurn(null, { question: q, key, evidence: {} }, "m1");
}

async function withProvider(handler, fn) {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), body: JSON.parse(init.body) });
    return handler();
  };
  try {
    await fn(calls);
  } finally {
    globalThis.fetch = original;
  }
}
const ok = (data = generated) =>
  Response.json({ choices: [{ message: { content: JSON.stringify(data) } }] });

test("first generation replaces topic defaults and leaves user notes untouched", () => {
  const m = { ...matter(), notes: "My private note" };
  const next = mergePreparation(m, generated);
  assert.deepEqual(next.steps, generated.steps);
  assert.deepEqual(next.checks, [false, false, false, false]);
  assert.deepEqual(next.summary, generated.summary);
  assert.equal(next.notes, "My private note");
  assert.equal(next.prep.status, "generated");
  assert.equal(needsPreparation(next), false);
});

test("later turns keep checked, edited and added items and do not restore removed ones", () => {
  let m = mergePreparation({ ...matter(), notes: "Keep this" }, generated);
  m = toggleStep(m, 0);
  m = editStep(m, 1, "Save my screenshots in a separate folder");
  m = removeStep(m, 2);
  m = addStep(m, "Talk to my co-founder");
  m = appendTurn(m, { question: "What else should I collect?", key: "other" }, "m1");
  const next = mergePreparation(m, {
    steps: [
      ...generated.steps.slice(0, 3),
      "List customers who confused the two businesses",
    ],
    summary: ["The user wants to collect more records.", "Customer reactions are unknown."],
  });
  assert.deepEqual(next.steps, [
    generated.steps[0],
    "Save my screenshots in a separate folder",
    generated.steps[3],
    "Talk to my co-founder",
    "List customers who confused the two businesses",
  ]);
  assert.deepEqual(next.checks, [true, false, false, false, false]);
  assert.equal(next.notes, "Keep this");
});

test("changes made before generation finishes survive the generated checklist", () => {
  let m = matter();
  m = toggleStep(m, 0);
  m = editStep(m, 1, "My own edited step");
  m = addStep(m, "My own added step");
  m = removeStep(m, 2);
  const next = mergePreparation(m, generated);
  assert.equal(next.steps[0], "Note the last known time and place");
  assert.equal(next.checks[0], true);
  assert.ok(next.steps.includes("My own edited step"));
  assert.ok(next.steps.includes("My own added step"));
  assert.ok(!next.steps.includes("Find any proof of ownership"));
});

test("starting with another topic does not overwrite an existing generated or edited checklist", () => {
  const start = matter("rental deposit", "other");
  const edited = addStep(start, "Keep the lease");
  const next = appendTurn(edited, { question: "My phone was stolen", key: "theft" }, "m1");
  assert.deepEqual(next.steps, edited.steps);
  const gen = mergePreparation(start, generated);
  const later = appendTurn(gen, { question: "My phone was stolen", key: "theft" }, "m1");
  assert.deepEqual(later.steps, generated.steps);
});

test("fallback keeps topic-based steps, previous summaries and user edits", () => {
  const m = { ...matter("My phone was stolen"), notes: "note" };
  const f = fallbackPreparation(m);
  assert.deepEqual(f.steps, prepare("", "theft").steps);
  assert.equal(f.notes, "note");
  assert.equal(f.prep.status, "fallback");

  const empty = { ...m, steps: [], checks: [] };
  assert.deepEqual(fallbackPreparation(empty).steps, prepare("", "theft").steps);

  let g = mergePreparation(m, generated);
  g = toggleStep(g, 1);
  const again = mergePreparation(g, { steps: ["only one"], summary: [] });
  assert.deepEqual(again.steps, g.steps);
  assert.deepEqual(again.checks, g.checks);
  assert.deepEqual(again.summary, g.summary);
});

test("preparation calls JSON mode with capped tokens and redacts every input field", async () => {
  await withProvider(() => ok(), async (calls) => {
    const body = {
      key: "theft",
      turns: [
        { question: "My name is Rahul Sharma and my phone was stolen. Call 9876543210", answer: "Write to person@example.com" },
        { question: "My PAN is ABCDE1234F", answer: "BNS s.303 may be relevant." },
      ],
      existing: ["Email other@example.org"],
      removed: ["Call 9876501234"],
      previousSummary: ["Previous contact third@example.net"],
    };
    const res = await POST(post(body));
    assert.equal(res.status, 200);
    const out = await res.json();
    assert.equal(out.fallback, false);
    assert.deepEqual(out.steps, generated.steps);
    assert.equal(calls.length, 1);
    const sent = calls[0].body;
    const text = JSON.stringify(sent.messages);
    for (const secret of [
      "Rahul", "9876543210", "person@example.com", "ABCDE1234F",
      "other@example.org", "9876501234", "third@example.net",
    ]) assert.ok(!text.includes(secret), secret);
    assert.ok(text.includes("[PHONE]"));
    assert.ok(text.includes("BNS s.303"));
    assert.deepEqual(sent.response_format, { type: "json_object" });
    assert.equal(sent.model, "test-model");
    assert.ok(sent.max_completion_tokens > 0 && sent.max_completion_tokens <= 1200);

    const m = matter("My phone was stolen; email me at person@example.com");
    m.notes = "Private notebook content";
    const payload = preparationPayload(m);
    assert.ok(!JSON.stringify(payload).includes("person@example.com"));
    assert.ok(!JSON.stringify(payload).includes("Private notebook content"));
  });
});

test("provider errors and invalid output return the topic-based fallback", async () => {
  for (const handler of [
    () => new Response("unavailable", { status: 500 }),
    () => { throw Error("network"); },
    () => Response.json({ choices: [{ message: { content: "not json" } }] }),
    () => ok({ steps: [], summary: [] }),
  ]) {
    await withProvider(handler, async () => {
      const res = await POST(post({ key: "fraud", turns: [{ question: "My phone was stolen" }] }));
      const out = await res.json();
      assert.equal(out.fallback, true);
      assert.deepEqual(out.steps, prepare("", "fraud").steps);
      const merged = mergePreparation(matter("My phone was stolen"), out);
      assert.deepEqual(merged.steps, prepare("", "theft").steps);
    });
  }
  const f = validatePreparation({ steps: generated.steps, summary: generated.summary });
  assert.ok(f);
});

test("preparation rejects foreign origins, wrong codes and oversized requests", async () => {
  await withProvider(() => ok(), async (calls) => {
    const body = { key: "theft", turns: [{ question: "My phone was stolen" }] };
    assert.equal((await POST(post(body, { headers: { origin: "https://evil.example" } }))).status, 403);
    const noOrigin = new Request("http://localhost/api/prepare", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    assert.equal((await POST(noOrigin)).status, 403);
    assert.equal((await POST(post(body, { headers: { authorization: "Bearer wrong" } }))).status, 403);
    assert.equal((await POST(post(null, { raw: "{" }))).status, 400);
    assert.equal((await POST(post({ turns: [] }))).status, 400);
    assert.equal((await POST(post(null, { raw: "x".repeat(25000) }))).status, 413);
    const danger = await POST(post({ key: "danger", turns: [{ question: "I am in danger" }] }));
    assert.equal((await danger.json()).fallback, true);
    assert.equal(calls.length, 0);
  });
});

test("preparation rate limits repeated requests", async () => {
  await withProvider(() => ok(), async (calls) => {
    const body = { key: "theft", turns: [{ question: "My phone was stolen" }] };
    for (let i = 0; i < 10; i++)
      assert.equal((await POST(post(body, { headers: { "x-forwarded-for": "10.9.9.9" } }))).status, 200);
    const res = await POST(post(body, { headers: { "x-forwarded-for": "10.9.9.9" } }));
    assert.equal(res.status, 429);
    assert.equal(calls.length, 10);
  });
});
