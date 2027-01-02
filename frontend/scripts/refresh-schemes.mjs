#!/usr/bin/env node
import { writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import {
  MYSCHEME_SEARCH_URL,
  USER_AGENT,
  FACET_ENRICHMENTS,
  parseMySchemeHit,
  buildCatalog,
} from "../src/lib/scheme-ingest.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = resolve(__dirname, "../src/lib/schemes_catalog.json");
const PAGE_SIZE = 100;
const CONCURRENCY = 3;
const DELAY_MS = 120;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchPage(q, from, retries = 3) {
  const url =
    MYSCHEME_SEARCH_URL +
    "?lang=en&q=" +
    encodeURIComponent(JSON.stringify(q)) +
    "&keyword=&sort=&from=" +
    from +
    "&size=" +
    PAGE_SIZE;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, {
        headers: {
          "User-Agent": USER_AGENT,
          Accept: "application/json",
          Referer: "https://www.myscheme.gov.in/search",
        },
        signal: AbortSignal.timeout(20000),
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const json = await res.json();
      const hits = json?.data?.hits;
      if (!hits || !Array.isArray(hits.items)) throw new Error("Unexpected response shape");
      return {
        items: hits.items,
        total: Number(hits.page?.total || hits.items.length),
      };
    } catch (err) {
      if (attempt === retries) throw err;
      await sleep(500 * attempt);
    }
  }
}

async function fetchAllHits(q) {
  const first = await fetchPage(q, 0);
  const all = [...first.items];
  const offsets = [];
  for (let from = PAGE_SIZE; from < first.total; from += PAGE_SIZE) offsets.push(from);
  for (let i = 0; i < offsets.length; i += CONCURRENCY) {
    const batch = offsets.slice(i, i + CONCURRENCY);
    const pages = await Promise.all(batch.map((from) => fetchPage(q, from)));
    for (const p of pages) all.push(...p.items);
    if (i + CONCURRENCY < offsets.length) await sleep(DELAY_MS);
  }
  return { items: all, total: first.total };
}

async function main() {
  console.log("Fetching full myScheme catalogue...");
  const base = await fetchAllHits([]);
  const byId = new Map();
  for (const hit of base.items) {
    const parsed = parseMySchemeHit(hit);
    if (parsed) byId.set(parsed.id, parsed);
  }
  console.log(`Fetched ${byId.size} unique schemes (upstream total: ${base.total})`);
  if (byId.size < 1000) {
    throw new Error(`Refusing to overwrite snapshot with only ${byId.size} schemes`);
  }

  for (const rule of FACET_ENRICHMENTS) {
    for (const val of rule.values) {
      const { items } = await fetchAllHits([{ identifier: rule.identifier, value: val }]);
      let matched = 0;
      for (const hit of items) {
        const slug = hit?.fields?.slug;
        const rec = slug ? byId.get(String(slug).trim()) : null;
        if (!rec) continue;
        matched++;
        if (rule.boolean) {
          rec[rule.field] = true;
        } else {
          if (!rec[rule.field]) rec[rule.field] = [];
          if (!rec[rule.field].includes(val)) rec[rule.field].push(val);
        }
      }
      console.log(`  facet ${rule.identifier}=${val}: ${matched} schemes`);
      await sleep(DELAY_MS);
    }
  }

  const catalog = buildCatalog([...byId.values()]);
  const json = JSON.stringify(catalog);
  writeFileSync(OUT_PATH, json);
  console.log(
    `Wrote ${OUT_PATH} (${(json.length / 1024 / 1024).toFixed(2)} MB): ${catalog.total} schemes (${catalog.central} central, ${catalog.state} state, ${Object.keys(catalog.stateCounts).length} states/UTs)`,
  );
}

main().catch((err) => {
  console.error("Refresh failed:", err);
  process.exit(1);
});
