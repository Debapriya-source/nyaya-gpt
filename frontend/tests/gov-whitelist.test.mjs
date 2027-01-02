import test from "node:test";
import assert from "node:assert/strict";
import { GOV_WHITELIST_DOMAINS, isWhitelistedUrl } from "../src/lib/gov-whitelist.mjs";
import { buildBraveQuery, searchGovWeb, clearGovSearchCache } from "../src/lib/gov-search.mjs";

test("whitelist contains only official government, court and regulator domains", () => {
  const officialRegulators = new Set(["cert-in.org.in", "rbi.org.in"]);
  for (const domain of GOV_WHITELIST_DOMAINS) {
    assert.ok(
      domain === "india.gov.in" || /^(?:[a-z0-9-]+\.)+(gov|nic)\.in$/.test(domain) || officialRegulators.has(domain),
      domain,
    );
  }
  assert.equal(isWhitelistedUrl("https://prsindia.org/billtrack"), false);
  assert.equal(isWhitelistedUrl("https://www.prsindia.org/billtrack"), false);
  for (const q of ["latest amendment gazette", "an unfamiliar legal question"])
    assert.doesNotMatch(buildBraveQuery(q), /prsindia/);
});

test("whitelist accepts only HTTPS on exact hosts or true subdomains", () => {
  for (const domain of GOV_WHITELIST_DOMAINS) {
    assert.equal(isWhitelistedUrl("https://" + domain + "/page"), true, domain);
    assert.equal(isWhitelistedUrl("https://www." + domain + "/page"), true, domain);
    assert.equal(isWhitelistedUrl("http://" + domain + "/page"), false, domain);
    for (const bad of [
      "https://" + domain + ".evil.com/page",
      "https://evil" + domain + "/page",
      "https://evil-" + domain + "/page",
      "https://" + domain + "@evil.com/page",
      "https://evil.com/?next=https://" + domain,
      "https://evil.com/" + domain,
      "https://evil.com#" + domain,
      "https://user:password@" + domain + "/page",
      "https://" + domain + ":8443/page",
    ]) {
      assert.equal(isWhitelistedUrl(bad, [domain]), false, bad);

    }
  }
  for (const bad of ["https://sci.gov.in.evil.com", "https://evilsci.gov.in", "https://evil-sci.gov.in", "http://sci.gov.in"])
    assert.equal(isWhitelistedUrl(bad), false, bad);
  assert.equal(isWhitelistedUrl("https://SCI.GOV.IN/page"), true);
  assert.equal(isWhitelistedUrl("https://other.gov.in/page"), false);
  assert.equal(isWhitelistedUrl("//sci.gov.in/page"), false);
});

test("search rejects non-government and HTTP results and HTTP redirects", async () => {
  clearGovSearchCache();
  const fetched = [];
  const out = await searchGovWeb("unknown legal question", {
    env: { GOV_SEARCH_PROVIDER: "brave", BRAVE_API_KEY: "test-key" },
    fetchPages: true,
    fetchImpl: async (url) => {
      const u = String(url);
      fetched.push(u);
      if (u.endsWith("/rest/v1/rpc/claim_search_quota")) return Response.json(true);
      if (u.startsWith("https://api.search.brave.com"))
        return Response.json({ web: { results: [
          { title: "PRS", url: "https://prsindia.org/billtrack", description: "Not government" },
          { title: "Spoof", url: "https://sci.gov.in.evil.com/", description: "Spoofed" },
          { title: "HTTP", url: "http://sci.gov.in/", description: "Insecure" },
          { title: "Supreme Court", url: "https://sci.gov.in/page", description: "Official snippet" },
        ] } });
      if (u === "https://sci.gov.in/page")
        return new Response(null, { status: 302, headers: { location: "http://sci.gov.in/insecure" } });
      throw new Error("Unexpected fetch: " + u);
    },
  });
  assert.deepEqual(out.results.map((r) => r.url), ["https://sci.gov.in/page"]);
  assert.equal(out.results[0].text, "Official snippet");
  assert.equal(fetched.some((u) => u.startsWith("http://") || u.includes("prsindia") || u.includes("evil.com")), false);
  clearGovSearchCache();
});
