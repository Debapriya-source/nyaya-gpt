import test from "node:test";
import assert from "node:assert/strict";
import {
  schemeNeedsOfficialSearch,
  schemeChatRecord,
  SCHEME_QUESTIONS,
} from "../src/lib/scheme-chat.mjs";
import { schemeContextText, profileContextText, findScheme, parseSchemeRequest } from "../src/lib/scheme-context.mjs";
import { normalizeSchemeProfile } from "../src/lib/scheme-chat.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
delete process.env.LLM_API_KEY;
delete process.env.LLM_BASE_URL;
const { POST } = await import("../src/app/api/answer/route.js");

let ip = 0;
function post(body, headers = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + CODE,
      "x-forwarded-for": "10.9.0." + ++ip,
      ...headers,
    },
    body: JSON.stringify(body),
  });
}
async function events(res) {
  return (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
}
const delta = (d) => ({ choices: [{ delta: d }] });
function sse(chunks) {
  const body = chunks.map((c) => "data: " + JSON.stringify(c) + "\n\n").join("") + "data: [DONE]\n\n";
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

test("scheme request validation accepts catalog ids and caps the payload", () => {
  const ok = parseSchemeRequest({ id: "bharsha", profile: { age: "30", state: "West Bengal", gender: "man" } });
  assert.equal(ok.scheme.name, "BHARSHA");
  assert.deepEqual(ok.profile, { age: 30, state: "West Bengal", gender: "man" });
  assert.equal(parseSchemeRequest(undefined), null);
  assert.deepEqual(parseSchemeRequest("bharsha"), { error: "invalid" });
  assert.deepEqual(parseSchemeRequest({ id: "does-not-exist" }), { error: "unknown" });
  assert.deepEqual(parseSchemeRequest({ id: "../../etc" }), { error: "unknown" });
  assert.deepEqual(parseSchemeRequest({ id: "bharsha", junk: "x".repeat(2000) }), { error: "too-large" });
  assert.deepEqual(normalizeSchemeProfile({ age: 500, state: "<script>", gender: "robot", extra: 1 }), {});
});

test("scheme context comes from the catalog and includes level, ministry, eligibility and official link", () => {
  const text = schemeContextText(findScheme("yuvasree"));
  assert.match(text, /Scheme name: Yuvasree/);
  assert.match(text, /State government scheme/);
  assert.match(text, /West Bengal/);
  assert.match(text, /Labour Department/);
  assert.match(text, /Age: 18 to 45/);
  assert.match(text, /Required documents: not listed/);
  assert.match(text, /https:\/\/www\.myscheme\.gov\.in\/schemes\/yuvasree/);
  assert.equal(profileContextText({ age: 22, state: "West Bengal" }), "User details shared for eligibility guidance: age 22; state West Bengal.");
  assert.equal(profileContextText({}), "");
  assert.deepEqual(SCHEME_QUESTIONS, ["Am I eligible?", "What documents do I need?", "How do I apply?"]);
  assert.equal(schemeNeedsOfficialSearch("What documents do I need?"), true);
  assert.equal(schemeNeedsOfficialSearch("How do I apply?"), true);
  assert.equal(schemeNeedsOfficialSearch("Am I eligible?"), false);
});

test("scheme chat record is titled with the scheme name and keeps it after turns", async () => {
  const { appendTurn } = await import("../src/lib/chat.mjs");
  const rec = schemeChatRecord(findScheme("bharsha"), { age: "30", state: "West Bengal" }, "id-1");
  assert.equal(rec.title, "BHARSHA");
  assert.deepEqual(rec.turns, []);
  assert.deepEqual(rec.scheme.profile, { age: 30, state: "West Bengal" });
  const next = appendTurn(rec, { question: "Am I eligible?", key: "schemes" }, "id-1");
  assert.equal(next.title, "BHARSHA");
  assert.equal(next.scheme.id, "bharsha");
});

test("scheme chat answers from the scheme context and cites the official page", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return sse([delta({ content: "Based on the scheme details, BHARSHA is for unemployed youth aged 21 to 45 in West Bengal." })]);
  };
  try {
    const res = await POST(post({
      question: "Am I eligible? Call me on 98765 43210",
      scheme: { id: "bharsha", profile: { age: "30", state: "West Bengal", gender: "man" } },
    }));
    assert.equal(res.status, 200);
    const out = await events(res);
    assert.equal(out[0].type, "meta");
    assert.equal(out.at(-1).type, "done");
    assert.ok(out.at(-1).citations.some((c) => c.url === "https://www.myscheme.gov.in/schemes/bharsha"));
    const system = sent.messages[0].content;
    assert.match(system, /Scheme name: BHARSHA/);
    assert.match(system, /Never invent eligibility/);
    assert.match(system, /age 30; state West Bengal; gender Man/);
    assert.match(system, /Official scheme page: https:\/\/www\.myscheme\.gov\.in\/schemes\/bharsha/);
    assert.doesNotMatch(system, /\[URL\]/);
    assert.equal(out.at(-1).redacted, true);
    const user = sent.messages.at(-1).content;
    assert.doesNotMatch(user, /98765/);
    assert.equal(out.at(-1).redacted, true);
  } finally {
    globalThis.fetch = original;
  }
});

test("invalid scheme context is rejected and ordinary scheme questions show scheme matches", async () => {
  const bad = await POST(post({ question: "Am I eligible?", scheme: { id: "no-such-scheme" } }));
  assert.equal(bad.status, 400);
  const plain = await POST(post({ question: "Which government schemes can I apply for?", dryRun: true }));
  const out = await plain.json();
  assert.ok(out.schemeMatches.schemes.length > 0);
  const legacy = await POST(post({ question: "I don't want any schemes" }));
  assert.equal((await events(legacy))[0].reason, "schemes");
});

test("guest scheme chat works from the official origin", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => sse([delta({ content: "Yuvasree helps jobseekers in West Bengal." })]);
  try {
    const res = await POST(post({ question: "Am I eligible?", scheme: { id: "yuvasree" } }, {
      authorization: "",
      origin: "https://nyayagpt.debapriyadas.com",
    }));
    assert.equal(res.status, 200);
    const out = await events(res);
    assert.equal(out.at(-1).type, "done");
  } finally {
    globalThis.fetch = original;
  }
});
