import test from "node:test";
import assert from "node:assert/strict";
import { searchGovWeb, clearGovSearchCache } from "../src/lib/gov-search.mjs";
import { claimSearchQuota, searchCaps } from "../src/lib/gov-search-quota.mjs";

const env = { GOV_SEARCH_PROVIDER: "brave", BRAVE_API_KEY: "test-brave-key" };
const json = (data, status = 200, headers = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json", ...headers } });

function mock(brave = () => json({ web: { results: [
  { title: "RBI", url: "https://www.rbi.org.in/a", description: "Official guidance" },
] } })) {
  const calls = [];
  const counts = { month: 0, day: 0, ip: new Map() };
  const fetchImpl = async (url, init = {}) => {
    if (String(url).endsWith("/rest/v1/rpc/claim_search_quota")) {
      const p = JSON.parse(init.body);
      calls.push({ type: "claim", p });
      const ip = counts.ip.get(p.p_client) || 0;
      if (counts.month >= p.p_monthly_cap || counts.day >= p.p_daily_cap || ip >= 3) return json(false);
      counts.month++;
      counts.day++;
      counts.ip.set(p.p_client, ip + 1);
      return json(true);
    }
    calls.push({ type: "brave" });
    return brave();
  };
  return { calls, counts, fetchImpl };
}

test.beforeEach(() => clearGovSearchCache());

test("search caps default to 900 monthly and 30 daily, and accept environment overrides", async () => {
  assert.deepEqual(searchCaps({}), { monthly: 900, daily: 30 });
  assert.deepEqual(searchCaps({ GOV_SEARCH_MONTHLY_CAP: "10", GOV_SEARCH_DAILY_CAP: "2" }), { monthly: 10, daily: 2 });
  for (const invalid of ["0", "-1", "abc", "1.5"]) {
    const m = mock();
    const out = await searchGovWeb("RBI lending", { env: { ...env, GOV_SEARCH_DAILY_CAP: invalid }, fetchImpl: m.fetchImpl });
    assert.equal(out.reason, "quota");
    assert.equal(m.calls.length, 0);
  }
});

test("monthly, daily and per-IP caps prevent extra Brave calls", async () => {
  for (const [overrides, sameIp, expected] of [
    [{ GOV_SEARCH_MONTHLY_CAP: "1", GOV_SEARCH_DAILY_CAP: "5" }, false, 1],
    [{ GOV_SEARCH_MONTHLY_CAP: "5", GOV_SEARCH_DAILY_CAP: "2" }, false, 2],
    [{}, true, 3],
  ]) {
    clearGovSearchCache();
    const m = mock();
    for (let i = 0; i <= expected; i++) {
      const out = await searchGovWeb("RBI lending " + i, {
        env: { ...env, ...overrides },
        fetchImpl: m.fetchImpl,
        ip: sameIp ? "192.0.2.1" : "192.0.2." + (i + 1),
      });
      assert.equal(out.reason, i < expected ? "ok" : "quota");
    }
    assert.equal(m.calls[0].type, "claim");
    assert.equal(m.calls[1].type, "brave");
    assert.equal(m.calls.filter((c) => c.type === "brave").length, expected);
    assert.match(m.calls[0].p.p_client, /^[0-9a-f]{64}$/);
    assert.ok(!JSON.stringify(m.calls).includes("192.0.2."));
  }
});

test("cached searches do not claim additional quota", async () => {
  const m = mock();
  const options = { env: { ...env, GOV_SEARCH_DAILY_CAP: "1" }, fetchImpl: m.fetchImpl, ip: "192.0.2.1" };
  assert.equal((await searchGovWeb("RBI lending", options)).reason, "ok");
  const again = await searchGovWeb("RBI lending", options);
  assert.equal(again.cached, true);
  assert.equal(m.counts.day, 1);
  assert.equal(m.calls.length, 2);
});

test("search fails closed when the quota RPC errors, times out or returns unexpected data", async () => {
  for (const mode of ["http", "throw", "timeout", "string"]) {
    clearGovSearchCache();
    let brave = 0;
    const out = await searchGovWeb("RBI lending", {
      env,
      quotaTimeoutMs: 20,
      fetchImpl: async (url) => {
        if (!String(url).endsWith("/rest/v1/rpc/claim_search_quota")) {
          brave++;
          throw new Error("unexpected Brave call");
        }
        if (mode === "http") return json({ message: "error" }, 500);
        if (mode === "throw") throw new Error("network");
        if (mode === "timeout") return new Promise(() => {});
        return json("true");
      },
    });
    assert.equal(out.reason, "quota-unavailable");
    assert.deepEqual(out.results, []);
    assert.equal(brave, 0);
  }
  const denied = await claimSearchQuota({ env, fetchImpl: async () => json(false) });
  assert.equal(denied.allowed, false);
});

test("Brave 402 and 429 responses skip search without retrying and pause further requests", async () => {
  for (const [status, code] of [[402, "CREDIT_EXHAUSTED"], [402, "USAGE_LIMIT_EXCEEDED"], [429, "QUOTA_LIMITED"], [429, "RATE_LIMITED"]]) {
    clearGovSearchCache();
    const m = mock(() => json({ error: { code, status } }, status, { "x-ratelimit-reset": "1, 1000" }));
    const out = await searchGovWeb("RBI lending", { env, fetchImpl: m.fetchImpl });
    assert.equal(out.reason, "provider-limit");
    assert.deepEqual(out.results, []);
    const next = await searchGovWeb("RBI another question", { env, fetchImpl: m.fetchImpl });
    assert.equal(next.reason, "provider-limit");
    assert.equal(m.calls.filter((c) => c.type === "brave").length, 1);
    assert.equal(m.counts.day, 1);
  }
});

test("Brave monthly remaining header stops later searches, while no monthly limit is ignored", async () => {
  for (const [limit, remaining, blocked] of [["50, 10", "49, 0", true], ["50, 0", "49, 0", false], ["50, 10", "49, 5", false]]) {
    clearGovSearchCache();
    const m = mock(() => json({ web: { results: [
      { title: "RBI", url: "https://www.rbi.org.in/a", description: "Official guidance" },
    ] } }, 200, {
      "x-ratelimit-limit": limit,
      "x-ratelimit-remaining": remaining,
      "x-ratelimit-reset": "1, 1000",
    }));
    assert.equal((await searchGovWeb("RBI lending", { env, fetchImpl: m.fetchImpl })).results.length, 1);
    const next = await searchGovWeb("RBI another question", { env, fetchImpl: m.fetchImpl });
    assert.equal(next.reason, blocked ? "provider-limit" : "ok");
  }
});
