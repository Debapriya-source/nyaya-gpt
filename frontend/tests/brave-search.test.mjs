import test from "node:test";
import assert from "node:assert/strict";
import {
  buildBraveQuery,
  searchGovWeb,
  clearGovSearchCache,
  needsOfficialGuidance,
} from "../src/lib/gov-search.mjs";
import { GOV_WHITELIST_DOMAINS } from "../src/lib/gov-whitelist.mjs";
import { POST } from "../src/app/api/answer/route.js";

const CODE = "test-access-code-for-brave-search";
const env = { GOV_SEARCH_PROVIDER: "brave", BRAVE_API_KEY: "test-brave-key" };
const json = (data) => new Response(JSON.stringify(data), { status: 200, headers: { "content-type": "application/json" } });
const sse = (parts) => new Response(
  parts.map((content) => "data: " + JSON.stringify({ choices: [{ delta: { content } }] }) + "\n\n").join("") + "data: [DONE]\n\n",
  { status: 200, headers: { "content-type": "text/event-stream" } },
);
const sites = (q) => [...q.matchAll(/site:([a-z0-9.-]+)/g)].map((m) => m[1]);

test("Brave queries use topic-specific whitelisted sites within Brave limits", () => {
  assert.equal(sites(buildBraveQuery("What is the current process to file a consumer complaint on e-Daakhil?"))[0], "edaakhil.nic.in");
  assert.equal(sites(buildBraveQuery("What did RBI say about digital lending guidelines?"))[0], "rbi.org.in");
  assert.equal(sites(buildBraveQuery("SEBI mutual fund rules"))[0], "sebi.gov.in");
  assert.equal(sites(buildBraveQuery("income tax return"))[0], "incometax.gov.in");
  assert.equal(sites(buildBraveQuery("minimum wages for workers"))[0], "labour.gov.in");
  const long = buildBraveQuery("consumer bank SEBI cyber trademark ".repeat(30));
  assert.ok(long.length <= 400);
  assert.ok(long.split(/\s+/).length <= 50);
  for (const q of [long, buildBraveQuery("unfamiliar legal question"), buildBraveQuery("site:evil.example OR test")]) {
    assert.ok(sites(q).length > 0 && sites(q).length <= 6);
    for (const d of sites(q)) assert.ok(GOV_WHITELIST_DOMAINS.includes(d), d);
  }
});

test("Brave sends one redacted request, filters results and caches them", async () => {
  clearGovSearchCache();
  const calls = [];
  const fetchImpl = async (url, init) => {
    if (String(url).endsWith("/rest/v1/rpc/claim_search_quota")) return json(true);
    calls.push({ url: String(url), init });
    return json({ web: { results: [
      { title: "Bad", url: "https://rbi.org.in.evil.example/a", description: "Ignore this" },
      { title: "<b>RBI</b> lending", url: "https://www.rbi.org.in/lending", description: "<strong>Digital</strong> lending rules &amp; duties", extra_snippets: ["Lenders must disclose terms."] },
    ] } });
  };
  const q = "RBI digital lending, email me at person@example.com or 9876543210";
  const out = await searchGovWeb(q, { env, fetchImpl });
  assert.equal(calls.length, 1);
  const url = new URL(calls[0].url);
  assert.equal(url.hostname, "api.search.brave.com");
  assert.equal(calls[0].init.headers["X-Subscription-Token"], "test-brave-key");
  assert.ok(calls[0].init.signal);
  assert.doesNotMatch(url.searchParams.get("q"), /person@example|9876543210|PHONE|EMAIL/);
  assert.equal(out.results.length, 1);
  assert.equal(out.results[0].title, "RBI lending");
  assert.match(out.results[0].text, /Digital lending rules & duties/);
  assert.match(out.results[0].text, /disclose terms/);
  await searchGovWeb(q, { env, fetchImpl });
  assert.equal(calls.length, 1);
});

test("Brave page fetching does not follow redirects outside the whitelist", async () => {
  clearGovSearchCache();
  let calls = 0;
  const out = await searchGovWeb("RBI lending", {
    env,
    fetchPages: true,
    fetchImpl: async (url) => {
      if (String(url).endsWith("/rest/v1/rpc/claim_search_quota")) return json(true);
      calls++;
      if (String(url).startsWith("https://api.search.brave.com"))
        return json({ web: { results: [{ title: "RBI", url: "https://www.rbi.org.in/a", description: "Search snippet" }] } });
      assert.equal(String(url), "https://www.rbi.org.in/a");
      return new Response(null, { status: 302, headers: { location: "https://evil.example/a" } });
    },
  });
  assert.equal(calls, 2);
  assert.equal(out.results[0].text, "Search snippet");
});

test("Brave no-ops without its key and handles timeouts", async () => {
  clearGovSearchCache();
  let calls = 0;
  const missing = await searchGovWeb("RBI", { env: { GOV_SEARCH_PROVIDER: "brave" }, fetchImpl: async () => { calls++; } });
  assert.equal(missing.enabled, false);
  assert.equal(calls, 0);
  const failed = await searchGovWeb("RBI", {
    env,
    timeoutMs: 10,
    fetchImpl: async (_url, init) => String(_url).endsWith("/rest/v1/rpc/claim_search_quota") ? json(true) : new Promise((_resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("test timeout")), 1000);
      init.signal.addEventListener("abort", () => { clearTimeout(timer); reject(init.signal.error); });
    }),
  });
  assert.equal(failed.reason, "error");
  assert.deepEqual(failed.results, []);
});

test("regulatory and portal questions trigger official search while covered statutes do not", () => {
  const records = [{ act: "Consumer Protection Act, 2019", title: "Complaints", text: "A consumer may file a complaint." }];
  assert.equal(needsOfficialGuidance("How to file a consumer complaint on e-Daakhil?", records), true);
  assert.equal(needsOfficialGuidance("What did RBI say about digital lending guidelines?", records), true);
  assert.equal(needsOfficialGuidance("My phone was stolen, what is the law for theft?", records), false);
  assert.equal(needsOfficialGuidance("My cheque bounced due to insufficient funds", records), false);
});

async function withRoute(fn, modelParts) {
  const keys = ["GROQ_API_KEY", "NYAYA_ACCESS_CODE", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "GROQ_MODEL", "GOV_SEARCH_PROVIDER", "BRAVE_API_KEY"];
  const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
  for (const k of keys) delete process.env[k];
  Object.assign(process.env, env, { GROQ_API_KEY: "test-key", NYAYA_ACCESS_CODE: CODE });
  const original = globalThis.fetch;
  const calls = { brave: [], model: [] };
  clearGovSearchCache();
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u.startsWith("https://api.search.brave.com")) {
      calls.brave.push(new URL(u).searchParams.get("q"));
      return json({ web: { results: [{ title: "Official guidance", url: "https://www.rbi.org.in/guidance.pdf", description: "Official guidance on the requested process." }] } });
    }
    if (u.endsWith("/rest/v1/rpc/claim_search_quota")) return json(true);
    if (u.includes("/rest/v1/rpc/")) return json([]);
    if (u.includes("/chat/completions")) {
      calls.model.push(JSON.parse(init.body));
      return sse(modelParts[Math.min(calls.model.length - 1, modelParts.length - 1)]);
    }
    return new Response("", { status: 404 });
  };
  let n = 0;
  const ask = async (question) => {
    const res = await POST(new Request("http://localhost/api/answer", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer " + CODE, "x-forwarded-for": "10.9.0." + ++n },
      body: JSON.stringify({ question }),
    }));
    return (await res.text()).split("\n").filter(Boolean).map((l) => JSON.parse(l));
  };
  try {
    await fn({ ask, calls });
  } finally {
    globalThis.fetch = original;
    for (const k of keys) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
    clearGovSearchCache();
  }
}

test("answer route searches official sites for outside-corpus questions and cites them", async () => {
  await withRoute(async ({ ask, calls }) => {
    const out = await ask("What did RBI say about digital lending guidelines? My email is person@example.com");
    assert.equal(calls.brave.length, 1);
    assert.doesNotMatch(calls.brave[0], /person@example/);
    assert.match(out.at(-1).answer, /rbi.org.in/);
    assert.equal(out.at(-1).citations[0].url, "https://www.rbi.org.in/guidance.pdf");
  }, [["Official guidance applies (rbi.org.in)."]]);
});

test("answer route does not search for straightforward theft", async () => {
  await withRoute(async ({ ask, calls }) => {
    const out = await ask("What is theft?");
    assert.equal(calls.brave.length, 0);
    assert.equal(out.at(-1).citations[0].id, "BNS:303");
  }, [["Theft is defined in BNS s.303."]]);
});

test("answer route searches once when the model signals insufficient material", async () => {
  await withRoute(async ({ ask, calls }) => {
    const out = await ask("What is theft?");
    assert.equal(calls.brave.length, 1);
    assert.equal(calls.model.length, 2);
    assert.match(calls.model[1].messages[0].content, /Official web source/);
    assert.equal(out.filter((e) => e.type === "token").map((e) => e.text).join("").trim(), "See the official guidance (rbi.org.in).");
    assert.equal(out.at(-1).citations[0].url, "https://www.rbi.org.in/guidance.pdf");
  }, [
    [["[[SE", "ARCH]] I am not sure."]],
    [["[[SEARCH]] See the official guidance (rbi.org.in)."]],
  ].length ? [
    ["[[SE", "ARCH]] I am not sure."],
    ["[[SEARCH]] See the official guidance (rbi.org.in)."],
  ] : []);
});
