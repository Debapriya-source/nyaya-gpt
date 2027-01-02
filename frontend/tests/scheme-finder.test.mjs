import test from "node:test";
import assert from "node:assert/strict";
import {
  classifySchemeIntent,
  extractSchemeFilters,
  mergeSchemeFilters,
} from "../src/lib/scheme-finder.mjs";
import { findSchemeMatches, schemeFinderContext } from "../src/lib/scheme-finder-server.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
delete process.env.LLM_API_KEY;
delete process.env.LLM_BASE_URL;
delete process.env.LLM_MODEL;
delete process.env.GEMINI_API_KEY;
const { POST } = await import("../src/app/api/answer/route.js");

let ip = 0;
function post(body, headers = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + CODE,
      "x-forwarded-for": "10.19.0." + ++ip,
      ...headers,
    },
    body: JSON.stringify(body),
  });
}
async function events(res) {
  return (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
}
function sse(text) {
  return new Response(
    "data: " + JSON.stringify({ choices: [{ delta: { content: text } }] }) + "\n\ndata: [DONE]\n\n",
    { status: 200, headers: { "content-type": "text/event-stream" } },
  );
}

test("classifier detects English and Hinglish scheme questions and specific support needs", () => {
  for (const q of [
    "Which government schemes can I apply for?",
    "kisan ke liye koi yojana hai?",
    "buzurgon ko bhatta milega?",
    "How do I get a pension?",
    "Any scholarship for girls?",
    "solar subsidy",
    "I need a loan to start a business",
    "What benefits are available?",
    "welfare programmes",
    "sarkari madad chahiye",
    "What help can I get?",
    "सरकारी योजना के बारे में बताएं",
  ]) assert.equal(classifySchemeIntent(q).kind, "direct", q);
  assert.deepEqual(classifySchemeIntent("I am facing domestic violence"), {
    triggered: true, kind: "support", support: "domestic-violence",
  });
  assert.deepEqual(classifySchemeIntent("My crops were destroyed by floods"), {
    triggered: true, kind: "support", support: "crop-loss",
  });
});

test("classifier does not trigger on pure legal questions", () => {
  for (const q of [
    "What is theft?",
    "How do I file an FIR?",
    "I want a divorce",
    "My phone was stolen in West Bengal",
    "Someone cheated me through a Ponzi scheme",
    "Give the accused the benefit of doubt",
    "I got a missing product in my Amazon parcel",
  ]) {
    assert.equal(classifySchemeIntent(q).triggered, false, q);
    assert.equal(findSchemeMatches(q), null, q);
  }
});

test("extraction reads state, age, gender, occupation and social category", () => {
  assert.deepEqual(
    extractSchemeFilters("I am 25, a woman from WB. Any scholarship for SC students?"),
    { state: "West Bengal", age: 25, gender: "woman", status: "student", caste: "SC" },
  );
  assert.equal(extractSchemeFilters("UP me farmer ke liye yojana").state, "Uttar Pradesh");
  assert.equal(extractSchemeFilters("schemes in Tamil Nadu").state, "Tamil Nadu");
  assert.equal(extractSchemeFilters("help me set up a business, any loan?").state, undefined);
  assert.equal(extractSchemeFilters("I am 25").age, 25);
  assert.equal(extractSchemeFilters("meri umar 62 hai, pension").age, 62);
  assert.equal(extractSchemeFilters("I am a 30 year old man").gender, "man");
  assert.equal(extractSchemeFilters("farmer schemes").status, "farmer");
  assert.equal(extractSchemeFilters("I am unemployed").status, "unemployed");
  assert.equal(extractSchemeFilters("I am a widow").widow, true);
  assert.equal(extractSchemeFilters("pension for disabled people").disability, "yes");
  assert.equal(extractSchemeFilters("scholarships for ST students").caste, "ST");
  assert.equal(extractSchemeFilters("OBC schemes").caste, "OBC");
  assert.equal(extractSchemeFilters("SC judgment on divorce").caste, undefined);
});

test("question details override the saved profile and missing state uses central schemes", () => {
  const profile = { age: 40, state: "Bihar", gender: "man" };
  const merged = mergeSchemeFilters("I am 25 years old. Any pension scheme?", profile);
  assert.equal(merged.age, 25);
  assert.equal(merged.state, "Bihar");
  assert.equal(merged.gender, "man");

  const central = findSchemeMatches("Which government schemes can I get?");
  assert.equal(central.needsState, true);
  assert.ok(central.schemes.length >= 5 && central.schemes.length <= 8);
  assert.ok(central.schemes.every((s) => s.level === "Central"));
  assert.match(schemeFinderContext(central), /No state was provided/);

  const fromProfile = findSchemeMatches("Any schemes for me?", { profile });
  assert.equal(fromProfile.filters.state, "Bihar");
  assert.equal(fromProfile.needsState, false);
  assert.ok(fromProfile.schemes.every((s) => s.level === "Central" || s.level.includes("Bihar")));

  assert.ok(findSchemeMatches("My crops were destroyed by floods").schemes.some((s) => s.id === "pmfby"));
  assert.ok(findSchemeMatches("I am facing domestic violence").schemes.some((s) => s.id === "whl-181"));
});

test("scheme question injects catalog matches into a single model call and redacts personal data", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), body: init?.body ? JSON.parse(init.body) : null });
    return sse("PM-KISAN may support landholding farmers. Check the official page.");
  };
  try {
    const out = await events(await POST(post({
      question: "I am a farmer from WB. Which yojana can I get? Call 9876543210",
    })));
    assert.equal(calls.length, 1);
    const sent = calls[0].body.messages;
    const system = sent[0].content;
    const card = out.find((e) => e.type === "done")?.schemeMatches;
    assert.ok(card);
    assert.equal(out[0].type, "meta");
    assert.deepEqual(out[0].schemeMatches, card);
    assert.equal(card.filters.state, "West Bengal");
    for (const s of card.schemes) {
      assert.ok(system.includes(s.name));
      assert.ok(system.includes(s.level));
      assert.ok(system.includes(s.url));
      assert.equal(s.url, "https://www.myscheme.gov.in/schemes/" + s.id);
    }
    assert.match(system, /Benefit:/);
    assert.match(system, /Eligibility:/);
    assert.match(system, /Never invent eligibility/);
    assert.doesNotMatch(JSON.stringify(sent), /9876543210/);
    assert.match(sent.at(-1).content, /\[PHONE\]/);
    assert.equal(out.at(-1).redacted, true);
  } finally {
    globalThis.fetch = original;
  }
});

test("signed-in profile is loaded on the server while guests and invalid tokens get central schemes", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    url = String(url);
    calls.push(url);
    if (url.includes("/auth/v1/user")) {
      return init.headers.Authorization === "Bearer aaa.bbb.ccc"
        ? Response.json({ id: "user-1" })
        : new Response("{}", { status: 401 });
    }
    if (url.includes("/rest/v1/profiles"))
      return Response.json([{ date_of_birth: "1990-01-01", gender: "woman", state: "Kerala" }]);
    throw Error("Unexpected fetch " + url);
  };
  try {
    const signed = await (await POST(post(
      { question: "Which schemes can I apply for?", dryRun: true },
      { "X-Supabase-Authorization": "Bearer aaa.bbb.ccc" },
    ))).json();
    assert.equal(signed.schemeMatches.filters.state, "Kerala");
    assert.equal(signed.schemeMatches.filters.gender, "woman");
    assert.ok(Number.isInteger(signed.schemeMatches.filters.age));

    const invalid = await (await POST(post(
      { question: "Which schemes can I apply for?", dryRun: true },
      { "X-Supabase-Authorization": "Bearer bad.bad.bad" },
    ))).json();
    assert.equal(invalid.schemeMatches.needsState, true);

    const guest = await (await POST(post({ question: "Which schemes can I apply for?", dryRun: true }))).json();
    assert.equal(guest.schemeMatches.needsState, true);
    const none = await (await POST(post({ question: "What is theft?", dryRun: true }))).json();
    assert.equal(none.schemeMatches, null);

    const danger = await events(await POST(post({ question: "I am facing domestic violence" })));
    assert.equal(danger[0].type, "refuse");
    assert.equal(danger[0].reason, "danger");
    assert.ok(danger[0].schemeMatches.schemes.length);
    assert.ok(calls.every((u) => u.includes("supabase.co")));
  } finally {
    globalThis.fetch = original;
  }
});

test("ordinary legal questions do not receive scheme context", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    if (String(url).includes("groq.com")) {
      sent = JSON.parse(init.body);
      return sse("Theft is punishable under BNS s.303.");
    }
    return Response.json([]);
  };
  try {
    const out = await events(await POST(post({ question: "What is theft?" })));
    assert.equal(out.at(-1).type, "done");
    assert.equal(out.at(-1).schemeMatches, undefined);
    assert.doesNotMatch(sent.messages[0].content, /Government schemes found in the local catalog/);
  } finally {
    globalThis.fetch = original;
  }
});
