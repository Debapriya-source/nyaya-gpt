import test from "node:test";
import assert from "node:assert/strict";
import {
  stripHtmlToText,
  parseActItem,
  parseSectionItem,
  deduplicateSections,
} from "../src/lib/law-ingest.mjs";
import {
  parseActSectionQuery,
  buildFtsQuery,
  mergeLawResults,
  extractCitedIds,
  formatRecordCiteLabel,
} from "../src/lib/law-fts.mjs";
import { GOV_WHITELIST_DOMAINS, isWhitelistedUrl } from "../src/lib/gov-whitelist.mjs";
import { searchGovWeb, clearGovSearchCache } from "../src/lib/gov-search.mjs";

test("law-ingest strips HTML, decodes entities, skips repealed & local BNS/BNSS/BSA acts", () => {
  const html = "<p>(1) A registered trade mark &amp; logo&#39;s use<br/>shall not infringe.</p>";
  assert.equal(stripHtmlToText(html), "(1) A registered trade mark & logo's use\nshall not infringe.");

  const act = parseActItem({
    id: "uuid-1",
    handle: "123456789/495962",
    metadata: {
      "dc.identifier.actid": [{ value: "AC_TM_1999" }],
      "dc.title": [{ value: "The Trade Marks Act, 1999" }],
      "dc.date.actyear": [{ value: "1999" }],
      "dc.identifier.actnumber": [{ value: "47" }],
      "dc.identifier.act_repealed": [{ value: "false" }],
    },
  });
  assert.equal(act.act_name, "Trade Marks Act, 1999");
  assert.equal(act.act_url, "https://indiacode.gov.in/handle/123456789/495962");

  const actUrlMap = new Map([[act.act_id, act.act_url]]);
  const sec = parseSectionItem(
    {
      handle: "123456789/516625",
      metadata: {
        "dc.identifier.act_id": [{ value: "AC_TM_1999" }],
        "dc.identifier.act_name": [{ value: "The Trade Marks Act, 1999" }],
        "dc.date.act_year": [{ value: "1999" }],
        "dc.identifier.act_number": [{ value: "47" }],
        "dc.identifier.section_number": [{ value: "29" }],
        "dc.title": [{ value: "Infringement of registered trade marks." }],
        "dc.identifier.section_page_note": [{ value: "<span>(1) A registered trade mark is infringed by unauthorized use.</span>" }],
        "dc.identifier.act_repealed": [{ value: "false" }],
        "dc.identifier.repealed": [{ value: "false" }],
        "dc.identifier.state_name": [{ value: "CENTRAL" }],
      },
    },
    actUrlMap,
  );
  assert.equal(sec.id, "IC:1999-47:29");
  assert.equal(sec.act_name, "Trade Marks Act, 1999");
  assert.equal(sec.url, "https://indiacode.gov.in/handle/123456789/516625");

  // Repealed section is skipped
  const repealed = parseSectionItem({
    metadata: {
      "dc.identifier.act_name": [{ value: "Some Act, 1950" }],
      "dc.identifier.section_number": [{ value: "5" }],
      "dc.identifier.section_page_note": [{ value: "Some old text that was repealed long ago." }],
      "dc.identifier.repealed": [{ value: "true" }],
    },
  });
  assert.equal(repealed, null);

  // BNS is skipped to avoid duplicating local NCRB corpus
  const bns = parseSectionItem({
    metadata: {
      "dc.identifier.act_name": [{ value: "The Bharatiya Nyaya Sanhita, 2023" }],
      "dc.identifier.section_number": [{ value: "303" }],
      "dc.identifier.section_page_note": [{ value: "Whoever intending to take dishonestly any movable property..." }],
      "dc.identifier.act_repealed": [{ value: "false" }],
      "dc.identifier.repealed": [{ value: "false" }],
    },
  });
  assert.equal(bns, null);

  // Deduplication keeps longer text
  const deduped = deduplicateSections([
    { ...sec, text: "short text here" },
    { ...sec, text: "much longer authoritative section text here" },
  ]);
  assert.equal(deduped.length, 1);
  assert.match(deduped[0].text, /much longer/);
});

test("parseActSectionQuery & buildFtsQuery handle central acts and legal concepts", () => {
  assert.deepEqual(parseActSectionQuery("What is NI Act s.138?"), {
    actQuery: "Negotiable Instruments",
    section: "138",
  });
  assert.deepEqual(parseActSectionQuery("Explain section 29 of the Trade Marks Act, 1999"), {
    actQuery: "Trade Marks",
    section: "29",
  });
  assert.deepEqual(parseActSectionQuery("IT Act 43A compensation"), {
    actQuery: "Information Technology",
    section: "43A",
  });
  // Does not intercept BNS / Constitution
  assert.equal(parseActSectionQuery("BNS s.303"), null);
  assert.equal(parseActSectionQuery("Article 21"), null);

  const tmQuery = buildFtsQuery("Someone registered my startup name as a trademark / took my domain");
  assert.match(tmQuery, /trade <-> mark/);
  const chequeQuery = buildFtsQuery("My cheque bounced due to insufficient funds");
  assert.match(chequeQuery, /cheque/);
  assert.match(chequeQuery, /dishonour/);
});

test("mergeLawResults keeps strong local BNS matches first and promotes Central Acts for civil/IP", () => {
  const bns303 = { id: "BNS:303", act: "BNS", number: "303", title: "Theft", text: "..." };
  const tm29 = { id: "IC:1999-47:29", act: "Trade Marks Act, 1999", number: "29", title: "Infringement", rank: 0.85 };

  // Strong local theft -> BNS:303 first
  const theft = mergeLawResults({
    localRecords: [bns303],
    localTopScore: 80,
    remoteRecords: [tm29],
  });
  assert.equal(theft.records[0].id, "BNS:303");
  assert.equal(theft.weak, false);

  // Trademark query -> Trade Marks Act first over weak local match
  const tm = mergeLawResults({
    localRecords: [{ id: "BNSS:342", act: "BNSS", number: "342", title: "Corp" }],
    localTopScore: 11,
    remoteRecords: [tm29],
  });
  assert.equal(tm.records[0].id, "IC:1999-47:29");
  assert.equal(tm.weak, false);

  // Empty -> weak = true
  const empty = mergeLawResults({ localRecords: [], localTopScore: 0, remoteRecords: [] });
  assert.equal(empty.records.length, 0);
  assert.equal(empty.weak, true);
});

test("extractCitedIds parses generic central acts, aliases, legacy 4-source acts, and web sources", () => {
  const records = [
    { id: "BNS:303", act: "BNS", number: "303", title: "Theft" },
    { id: "IC:1999-47:29", act: "Trade Marks Act, 1999", number: "29", title: "Infringement" },
    { id: "IC:1881-26:138", act: "Negotiable Instruments Act, 1881", number: "138", title: "Dishonour" },
    { id: "WEB:1", type: "web", act: "ipindia.gov.in", number: "", title: "IP India TM FAQ" },
  ];
  assert.equal(formatRecordCiteLabel(records[1]), "Trade Marks Act, 1999, s.29");

  const ans1 = "Under Trade Marks Act, 1999, s.29, unauthorized use is infringement. See ipindia.gov.in.";
  assert.deepEqual(extractCitedIds(ans1, records), ["IC:1999-47:29", "WEB:1"]);

  const ans2 = "Under NI Act s.138, cheque dishonour is an offence, separate from theft under BNS s.303.";
  assert.deepEqual(extractCitedIds(ans2, records), ["BNS:303", "IC:1881-26:138"]);
});

test("whitelist enforcement strictly allows official domains and rejects lookalikes", () => {
  assert.ok(GOV_WHITELIST_DOMAINS.includes("indiacode.nic.in"));
  assert.ok(GOV_WHITELIST_DOMAINS.includes("ipindia.gov.in"));
  assert.equal(GOV_WHITELIST_DOMAINS.includes("prsindia.org"), false);

  assert.equal(isWhitelistedUrl("https://indiacode.gov.in/handle/123456789/516625"), true);
  assert.equal(isWhitelistedUrl("https://www.ipindia.gov.in/trade-marks.htm"), true);
  assert.equal(isWhitelistedUrl("https://sub.sci.gov.in/judgment/1"), true);

  // Reject non-whitelisted, lookalike, and non-http URLs
  assert.equal(isWhitelistedUrl("https://indiacode.nic.in.evil.com/fake"), false);
  assert.equal(isWhitelistedUrl("https://evil-ipindia.gov.in.attacker.org/"), false);
  assert.equal(isWhitelistedUrl("https://en.wikipedia.org/wiki/Indian_law"), false);
  assert.equal(isWhitelistedUrl("javascript:alert(1)"), false);
  assert.equal(isWhitelistedUrl("not-a-url"), false);
});

test("searchGovWeb no-ops cleanly without API key", async () => {
  clearGovSearchCache();
  let called = false;
  const res = await searchGovWeb("domain name dispute India", {
    env: {},
    fetchImpl: async () => {
      called = true;
      throw new Error("should not call fetch");
    },
  });
  assert.equal(res.enabled, false);
  assert.equal(res.reason, "no-key");
  assert.deepEqual(res.results, []);
  assert.equal(called, false);
});

test("searchGovWeb redacts PII and rejects non-whitelisted URLs returned by provider", async () => {
  clearGovSearchCache();
  let sentBody = null;
  const mockFetch = async (_url, init) => {
    if (String(_url).endsWith("/rest/v1/rpc/claim_search_quota")) return new Response("true", { status: 200 });
    sentBody = JSON.parse(init.body);
    return new Response(
      JSON.stringify({
        results: [
          {
            title: "Evil blog",
            url: "https://random-blog.com/trademark-guide",
            content: "Unverified blog advice",
          },
          {
            title: "Lookalike",
            url: "https://ipindia.gov.in.evil.com/phish",
            content: "Phishing site",
          },
          {
            title: "Trade Marks FAQs",
            url: "https://ipindia.gov.in/faq-tm.htm",
            content: "Official guidance on trademark opposition and rectification in India.",
          },
        ],
      }),
      { status: 200, headers: { "content-type": "application/json" } },
    );
  };

  const res = await searchGovWeb(
    "My name is Rahul Sharma, phone 9876543210, email rahul@example.com — trademark opposition",
    { env: { TAVILY_API_KEY: "tvly-test-key" }, fetchImpl: mockFetch },
  );

  assert.equal(res.enabled, true);
  assert.equal(res.reason, "ok");
  // PII must be redacted before leaving to provider
  assert.ok(!sentBody.query.includes("9876543210"));
  assert.ok(!sentBody.query.includes("rahul@example.com"));
  assert.ok(!sentBody.query.includes("Rahul Sharma"));
  // Only the whitelisted URL survives
  assert.equal(res.results.length, 1);
  assert.equal(res.results[0].url, "https://ipindia.gov.in/faq-tm.htm");
  assert.equal(res.results[0].act, "ipindia.gov.in");
  assert.equal(res.results[0].type, "web");
});
