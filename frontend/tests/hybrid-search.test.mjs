import test from "node:test";
import assert from "node:assert/strict";
import {
  chunkSectionText,
  buildChunkPrefix,
  buildSectionChunks,
  isDefinitionTitle,
} from "../src/lib/law-chunks.mjs";
import {
  reciprocalRankFusion,
  searchHybridLaws,
  mergeLawResults,
} from "../src/lib/law-fts.mjs";

test("chunkSectionText preserves short sections and chunks long sections with overlap and cap", () => {
  assert.deepEqual(chunkSectionText("Short legal provision."), ["Short legal provision."]);

  const sentence = "The tenant shall be entitled to refund of security deposit upon vacating the premises. ";
  const longText = sentence.repeat(40); // ~3,400 chars
  const chunks = chunkSectionText(longText, { maxChars: 1500, overlap: 150, maxChunks: 8 });
  assert.ok(chunks.length >= 2 && chunks.length <= 4, `expected 2-4 chunks, got ${chunks.length}`);
  for (const c of chunks) {
    assert.ok(c.length <= 1505, `chunk exceeded maxChars: ${c.length}`);
  }

  // Respects maxChunks cap on huge sections
  const huge = sentence.repeat(300);
  const capped = chunkSectionText(huge, { maxChars: 1500, overlap: 150, maxChunks: 8 });
  assert.equal(capped.length, 8);
});

test("buildSectionChunks prefixes act, section/article, heading and flags definitions", () => {
  assert.equal(isDefinitionTitle("Definitions."), true);
  assert.equal(isDefinitionTitle("Definition of theft"), true);
  assert.equal(isDefinitionTitle("Punishment for theft"), false);

  const chunks = buildSectionChunks({
    id: "CONST:21",
    act: "CONST",
    actFullName: "Constitution of India",
    number: "21",
    title: "Protection of life and personal liberty",
    text: "No person shall be deprived of his life or personal liberty except according to procedure established by law.",
    source: "local",
  });
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].id, "CONST:21#0");
  assert.equal(chunks[0].section_id, "CONST:21");
  assert.equal(chunks[0].source, "local");
  assert.equal(chunks[0].is_definition, false);
  assert.match(chunks[0].embed_text, /^Constitution of India, Article 21 — Protection of life/);

  const pref = buildChunkPrefix({
    actFullName: "Trade Marks Act, 1999",
    sectionNumber: "29",
    title: "Infringement of registered trade marks",
  });
  assert.equal(pref, "Trade Marks Act, 1999, Section 29 — Infringement of registered trade marks: ");
});

test("reciprocalRankFusion boosts items ranked in both lists and down-ranks definitions", () => {
  const defSec = { id: "IC:1:2", act: "Act A", number: "2", title: "Definitions.", text: "..." };
  const subSec = { id: "IC:1:29", act: "Act A", number: "29", title: "Infringement", text: "..." };
  const otherSec = { id: "IC:2:10", act: "Act B", number: "10", title: "Remedies", text: "..." };

  const fused = reciprocalRankFusion(
    [
      { records: [defSec, subSec], weight: 1.0 },
      { records: [subSec, otherSec], weight: 1.0 },
    ],
    { k: 50, limit: 5, wantsDefinition: false },
  );
  assert.equal(fused[0].id, "IC:1:29"); // Appeared in both lists
  assert.ok(fused.find((r) => r.id === "IC:1:2").rrfScore < fused.find((r) => r.id === "IC:2:10").rrfScore);

  // When user asks for definitions, definition section is not penalized
  const fusedDef = reciprocalRankFusion(
    [{ records: [defSec, subSec], weight: 1.0 }],
    { k: 50, limit: 5, wantsDefinition: true },
  );
  assert.equal(fusedDef[0].id, "IC:1:2");
});

test("searchHybridLaws hydrates local records and falls back to FTS when Edge Function fails", async () => {
  const localMap = new Map([
    [
      "BNS:85",
      {
        id: "BNS:85",
        act: "BNS",
        number: "85",
        title: "Husband or relative of husband of a woman subjecting her to cruelty",
        text: "Whoever, being the husband or the relative of the husband of a woman, subjects such woman to cruelty...",
        url: "https://indiacode.gov.in/#85",
      },
    ],
  ]);

  // 1. Hybrid success path with local hydration
  const resOk = await searchHybridLaws("my husband beats me", {
    hydrateLocal: (id) => localMap.get(id),
    fetchImpl: async (url) => {
      assert.match(String(url), /\/functions\/v1\/hybrid-search$/);
      return new Response(
        JSON.stringify({
          records: [
            {
              id: "BNS:85",
              source: "local",
              act_name: "BNS",
              section_number: "85",
              fts_rank: 0,
              sem_similarity: 0.87,
              rrf_score: 0.0196,
            },
          ],
          timing: { embedMs: 120, dbMs: 35 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    },
  });
  assert.equal(resOk.mode, "hybrid");
  assert.equal(resOk.records.length, 1);
  assert.equal(resOk.records[0].id, "BNS:85");
  assert.equal(resOk.records[0].semSimilarity, 0.87);
  assert.match(resOk.records[0].text, /cruelty/);

  // 2. Fallback to FTS when Edge Function returns 503
  const calls = [];
  const resFallback = await searchHybridLaws("cheque bounced insufficient funds", {
    fetchImpl: async (url) => {
      calls.push(String(url));
      if (String(url).includes("/functions/v1/hybrid-search")) {
        return new Response("Service Unavailable", { status: 503 });
      }
      if (String(url).includes("/rest/v1/rpc/search_law")) {
        return new Response(
          JSON.stringify([
            {
              id: "IC:1881-26:138",
              act_name: "Negotiable Instruments Act, 1881",
              section_number: "138",
              title: "Dishonour of cheque for insufficiency, etc., of funds in the account.",
              text: "Where any cheque drawn by a person...",
              rank: 0.72,
            },
          ]),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response("Not Found", { status: 404 });
    },
  });
  assert.equal(resFallback.mode, "fts-fallback");
  assert.equal(resFallback.records.length, 1);
  assert.equal(resFallback.records[0].id, "IC:1881-26:138");
  assert.equal(calls.length, 2);

  // 3. Fallback to FTS when Edge Function throws / times out
  const resTimeout = await searchHybridLaws("cheque bounced", {
    fetchImpl: async (url) => {
      if (String(url).includes("/functions/v1/hybrid-search")) {
        throw new Error("AbortError: timeout");
      }
      return new Response(
        JSON.stringify([
          {
            id: "IC:1881-26:138",
            act_name: "Negotiable Instruments Act, 1881",
            section_number: "138",
            title: "Dishonour of cheque",
            text: "Where any cheque...",
            rank: 0.65,
          },
        ]),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    },
  });
  assert.equal(resTimeout.mode, "fts-fallback");
  assert.equal(resTimeout.records[0].id, "IC:1881-26:138");
});

test("mergeLawResults suppresses web fallback on strong hybrid matches and triggers on weak ones", () => {
  const strongHybrid = mergeLawResults({
    localRecords: [],
    localTopScore: 0,
    remoteRecords: [
      {
        id: "IC:2019-35:2",
        act: "Consumer Protection Act, 2019",
        number: "35",
        title: "Manner in which complaint shall be made",
        text: "...",
        semSimilarity: 0.85,
        ftsRank: 0.1,
        rrfScore: 0.03,
      },
    ],
  });
  assert.equal(strongHybrid.weak, false);
  assert.equal(strongHybrid.records[0].id, "IC:2019-35:2");

  const weakHybrid = mergeLawResults({
    localRecords: [],
    localTopScore: 0,
    remoteRecords: [
      {
        id: "IC:1999-1:5",
        act: "Some Act",
        number: "5",
        title: "Misc",
        text: "...",
        semSimilarity: 0.68,
        ftsRank: 0,
        rrfScore: 0.015,
      },
    ],
  });
  assert.equal(weakHybrid.weak, true);
});
