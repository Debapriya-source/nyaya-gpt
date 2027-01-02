#!/usr/bin/env node
// Polite ingester for India Code (indiacode.gov.in) Central Acts & Sections.
// Saves normalized JSON to /workspace/nyaya-corpus/tmp/law_sections.json.

import { writeFileSync, mkdirSync, existsSync, readFileSync } from "node:fs";
import { parseActItem, parseSectionItem, deduplicateSections } from "../src/lib/law-ingest.mjs";

const BASE = "https://indiacode.gov.in/server/api";
const ACTS_COLL = "69a0c1fb-7b22-4481-b16a-1dc59b5d02e6";
const SEC_COLL = "9a5b5f4a-4ccf-4cef-9820-0d33f8a6707f";
const UA = "NyayaGPT-LawIndex/1.0 (+https://nyayagpt.debapriyadas.com; public-legal-information)";
const OUT_DIR = "/workspace/nyaya-corpus/tmp";
const OUT_FILE = OUT_DIR + "/law_sections.json";
const ACTS_FILE = OUT_DIR + "/indiacode_acts.json";
const PAGE_SIZE = 100;
const CONCURRENCY = 3;
const DELAY_MS = 120;

mkdirSync(OUT_DIR, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchPage(scope, page, size = PAGE_SIZE, retries = 4) {
  const url = `${BASE}/discover/search/objects?scope=${scope}&dsoType=item&size=${size}&page=${page}`;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { "User-Agent": UA, Accept: "application/json" },
        signal: AbortSignal.timeout(30000),
      });
      if (res.status === 429 || res.status >= 500) {
        const wait = Math.min(15000, 1000 * 2 ** attempt);
        await sleep(wait);
        continue;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status} on page ${page}`);
      const json = await res.json();
      const sr = json?._embedded?.searchResult;
      const objects = sr?._embedded?.objects || [];
      return {
        page: sr?.page || { number: page, totalPages: 0, totalElements: 0 },
        items: objects.map((o) => o?._embedded?.indexableObject).filter(Boolean),
      };
    } catch (err) {
      if (attempt === retries) throw err;
      await sleep(1000 * (attempt + 1));
    }
  }
  return { page: { number: page, totalPages: 0, totalElements: 0 }, items: [] };
}

async function fetchAllCollection(scope, label) {
  const first = await fetchPage(scope, 0);
  const totalPages = first.page.totalPages || 1;
  const totalElements = first.page.totalElements || first.items.length;
  console.log(`[${label}] totalElements=${totalElements}, totalPages=${totalPages}`);

  const allItems = [...first.items];
  let nextPage = 1;
  let completed = 1;
  const failedPages = [];

  async function worker() {
    while (true) {
      const p = nextPage++;
      if (p >= totalPages) return;
      try {
        await sleep(DELAY_MS);
        const res = await fetchPage(scope, p);
        allItems.push(...res.items);
      } catch (err) {
        console.error(`[${label}] page ${p} failed:`, err.message);
        failedPages.push(p);
      }
      completed++;
      if (completed % 25 === 0 || completed === totalPages) {
        console.log(`[${label}] progress ${completed}/${totalPages} pages (${allItems.length} items)`);
      }
    }
  }

  await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));

  // Retry any failed pages once sequentially
  for (const p of failedPages) {
    try {
      await sleep(500);
      const res = await fetchPage(scope, p, PAGE_SIZE, 5);
      allItems.push(...res.items);
      console.log(`[${label}] retried page ${p} OK`);
    } catch (err) {
      console.error(`[${label}] retry failed for page ${p}:`, err.message);
    }
  }

  return allItems;
}

const t0 = Date.now();
let actItems;
if (existsSync(ACTS_FILE)) {
  actItems = JSON.parse(readFileSync(ACTS_FILE, "utf8"));
  console.log(`[acts] loaded ${actItems.length} cached acts`);
} else {
  const rawActs = await fetchAllCollection(ACTS_COLL, "acts");
  actItems = rawActs.map(parseActItem).filter(Boolean);
  writeFileSync(ACTS_FILE, JSON.stringify(actItems, null, 2));
}

const actUrlMap = new Map();
const repealedActIds = new Set();
for (const a of actItems) {
  if (a.act_id && a.act_url) actUrlMap.set(a.act_id, a.act_url);
  if (a.repealed && a.act_id) repealedActIds.add(a.act_id);
}

const rawSections = await fetchAllCollection(SEC_COLL, "sections");
const parsed = [];
let skipped = 0;
for (const item of rawSections) {
  const row = parseSectionItem(item, actUrlMap);
  if (!row || repealedActIds.has(row.act_id)) {
    skipped++;
    continue;
  }
  parsed.push(row);
}

const deduped = deduplicateSections(parsed);
const uniqueActs = new Set(deduped.map((r) => r.act_id));
const totalChars = deduped.reduce((sum, r) => sum + r.text.length, 0);

writeFileSync(OUT_FILE, JSON.stringify(deduped));

const priorityChecks = [
  "Trade Marks",
  "Information Technology",
  "Consumer Protection",
  "Copyright",
  "Patents",
  "Companies",
  "Contract",
  "Specific Relief",
  "Transfer of Property",
  "Negotiable Instruments",
  "Arbitration",
  "Limitation",
  "Civil Procedure",
  "Hindu Marriage",
  "Special Marriage",
  "Hindu Succession",
  "Domestic Violence",
  "Sexual Harassment",
  "Protection of Children from Sexual Offences",
  "Scheduled Castes",
  "Narcotic Drugs",
  "Motor Vehicles",
  "Right to Information",
  "Juvenile Justice",
  "Dowry Prohibition",
  "Parents and Senior Citizens",
  "Code on Wages",
  "Digital Personal Data Protection",
  "Persons with Disabilities",
  "Legal Services Authorities",
];

const actNames = [...new Set(deduped.map((r) => r.act_name))];
const missing = [];
for (const p of priorityChecks) {
  const found = actNames.filter((n) => n.toLowerCase().includes(p.toLowerCase()));
  if (!found.length) missing.push(p);
}

console.log(`\n=== DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s ===`);
console.log(`Raw sections: ${rawSections.length}, Skipped: ${skipped}, Deduplicated: ${deduped.length}`);
console.log(`Unique Central Acts: ${uniqueActs.size}, Total text MB: ${(totalChars / 1e6).toFixed(2)}`);
console.log(`Priority acts matched: ${priorityChecks.length - missing.length}/${priorityChecks.length}`);
if (missing.length) console.log("Missing priority acts:", missing);
