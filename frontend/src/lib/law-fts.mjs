// Supabase Postgres full-text search across all 827 Central Acts (34,021 sections)
// ingested from India Code, plus generalized citation matching & hybrid result merging.

import { supabasePublicConfig } from "./supabase-server.mjs";

const FTS_TIMEOUT_MS = 4500;

// Common Indian statute abbreviations -> canonical Act name fragment for lookup_law_section
export const ACT_ALIASES = {
  "ni act": "Negotiable Instruments",
  "n.i. act": "Negotiable Instruments",
  "negotiable instruments": "Negotiable Instruments",
  "it act": "Information Technology",
  "i.t. act": "Information Technology",
  "information technology": "Information Technology",
  "tm act": "Trade Marks",
  "trademark act": "Trade Marks",
  "trade marks act": "Trade Marks",
  "trademarks act": "Trade Marks",
  "cpc": "Code of Civil Procedure",
  "civil procedure code": "Code of Civil Procedure",
  "cpa": "Consumer Protection",
  "consumer protection": "Consumer Protection",
  "posh": "Sexual Harassment of Women at Workplace",
  "posh act": "Sexual Harassment of Women at Workplace",
  "pocso": "Protection of Children from Sexual Offences",
  "pocso act": "Protection of Children from Sexual Offences",
  "dpdp": "Digital Personal Data Protection",
  "dpdp act": "Digital Personal Data Protection",
  "rti": "Right to Information",
  "rti act": "Right to Information",
  "mv act": "Motor Vehicles",
  "motor vehicles": "Motor Vehicles",
  "ndps": "Narcotic Drugs and Psychotropic Substances",
  "ndps act": "Narcotic Drugs and Psychotropic Substances",
  "hma": "Hindu Marriage",
  "hindu marriage": "Hindu Marriage",
  "sma": "Special Marriage",
  "special marriage": "Special Marriage",
  "hsa": "Hindu Succession",
  "hindu succession": "Hindu Succession",
  "dv act": "Protection of Women from Domestic Violence",
  "pwdva": "Protection of Women from Domestic Violence",
  "domestic violence act": "Protection of Women from Domestic Violence",
  "sc/st act": "Scheduled Castes and the Scheduled Tribes",
  "atrocities act": "Scheduled Castes and the Scheduled Tribes",
  "ibc": "Insolvency and Bankruptcy Code",
  "fema": "Foreign Exchange Management",
  "rera": "Real Estate (Regulation and Development)",
  "sebi act": "Securities and Exchange Board of India",
  "cgst": "Central Goods and Services Tax",
  "cgst act": "Central Goods and Services Tax",
  "gst act": "Central Goods and Services Tax",
  "jj act": "Juvenile Justice",
  "juvenile justice": "Juvenile Justice",
  "rpwd": "Rights of Persons with Disabilities",
  "rpwd act": "Rights of Persons with Disabilities",
  "lalsa": "Legal Services Authorities",
  "nalsa act": "Legal Services Authorities",
  "contract act": "Indian Contract",
  "companies act": "Companies Act",
  "copyright act": "Copyright Act",
  "patents act": "Patents Act",
  "arbitration act": "Arbitration and Conciliation",
  "limitation act": "Limitation Act",
  "specific relief": "Specific Relief",
  "transfer of property": "Transfer of Property",
  "dowry prohibition": "Dowry Prohibition",
  "senior citizens act": "Maintenance and Welfare of Parents and Senior Citizens",
  "code on wages": "Code on Wages",
  "minimum wages": "Minimum Wages",
  "income tax act": "Income-tax Act",
};

const LOCAL_ONLY_ACTS = /\b(?:bns|bnss|bsa|ipc|indian penal code|bharatiya nyaya|nagarik suraksha|sakshya adhiniyam|constitution)\b/i;

/**
 * Detects an explicit Central Act + section number query (excluding BNS/BNSS/BSA/IPC/Constitution).
 * Examples: "NI Act s.138", "Section 29 of Trade Marks Act", "IT Act 43A", "Consumer Protection Act 2019 s.35"
 */
export function parseActSectionQuery(question) {
  if (typeof question !== "string" || !question.trim()) return null;
  const q = question.toLowerCase().replace(/\s+/g, " ").trim();
  if (LOCAL_ONLY_ACTS.test(q)) return null;

  // 1. Check known abbreviations/aliases first
  const sortedAliases = Object.keys(ACT_ALIASES).sort((a, b) => b.length - a.length);
  for (const alias of sortedAliases) {
    const esc = alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    // "<alias> (year)? (s./sec./section)? <num>"
    const reAfter = new RegExp(
      "(?:^|\\W)" + esc + "(?:,?\\s+(?:18|19|20)\\d{2})?\\s*(?:sections?|sec\\.?|s\\.|§)?\\s*(\\d{1,3}[a-z]{0,2})\\b",
      "i",
    );
    const m1 = reAfter.exec(q);
    if (m1) return { actQuery: ACT_ALIASES[alias], section: m1[1].toUpperCase() };

    // "section <num> of (the)? <alias>"
    const reBefore = new RegExp(
      "\\b(?:sections?|sec\\.?|s\\.|§)\\s*(\\d{1,3}[a-z]{0,2})\\s*(?:of\\s+(?:the\\s+)?)?" + esc + "(?:$|\\W)",
      "i",
    );
    const m2 = reBefore.exec(q);
    if (m2) return { actQuery: ACT_ALIASES[alias], section: m2[1].toUpperCase() };
  }

  // 2. Generic "<Name> Act (, year)? s.<num>"
  const mGeneric1 =
    /\b([a-z][a-z\s&-]{2,45}\bact)(?:,?\s*(?:18|19|20)\d{2})?\s*(?:sections?|sec\.?|s\.|§)\s*(\d{1,3}[a-z]{0,2})\b/i.exec(
      q,
    );
  if (mGeneric1) {
    const actQuery = mGeneric1[1].replace(/^.*\b(?:under|in|of|the|about|explain|what is)\s+/i, "").trim();
    if (actQuery.length >= 5) return { actQuery, section: mGeneric1[2].toUpperCase() };
  }

  // 3. Generic "section <num> of (the)? <Name> Act"
  const mGeneric2 =
    /\b(?:sections?|sec\.?|s\.|§)\s*(\d{1,3}[a-z]{0,2})\s+of\s+(?:the\s+)?([a-z][a-z\s&-]{2,45}\bact)\b/i.exec(
      q,
    );
  if (mGeneric2) {
    return { actQuery: mGeneric2[2].trim(), section: mGeneric2[1].toUpperCase() };
  }

  return null;
}

const FTS_STOP = new Set(
  (
    "what does section under which about explain give please india indian question apply could should would anyone someone somebody person from this that when there with have will been were want know need tell help just legal advice general assistance common meaning define example examples the and for are was how can who why whom whose any all not but you your our their them they has had did does done into than then also only very more most some such shall may might must been being here out over after before between through during without within against upon each other same own too its me my we us he she his her am be do if or as at by on in to of an a is case law act took take taken got get getting make made using used use way rights right rule rules penalty punishment file filing against"
  ).split(" "),
);

// Everyday legal concepts -> Postgres tsquery clauses that match formal bare-act wording
const CONCEPT_EXPANSIONS = [
  [/\b(?:trademarks?|trade\s+marks?|brand\s+name|startup\s+name|business\s+name|logo\s+copied|passing\s+off)\b/i, "(trade <-> mark & (infringement | passing <-> off | rectify | relief))"],
  [/\b(?:domain\s*name|domain|cybersquatting|website\s+name)\b/i, "((trade <-> mark & (infringement | domain | registered)) | (computer <-> resource & (unauthorized | damage)))"],
  [/\b(?:cheque|check)\b.*\b(?:bounc\w*|dishonour\w*|insufficien\w*|return\w*)\b|\b(?:bounc\w*|dishonour\w*)\b.*\b(?:cheque|check)\b/i, "(cheque & (dishonour | insufficiency))"],
  [/\b(?:consumer|defective\s+product|deficiency\s+in\s+service|unfair\s+trade|warranty\s+refused|ecommerce\s+refund|consumer\s+complaint)\b/i, "(consumer & (complaint | defect | deficiency | unfair))"],
  [/\b(?:copyright|piracy|plagiarism)\b/i, "(copyright & infringement)"],
  [/\b(?:patent|patents|invention)\b/i, "(patent & invention)"],
  [/\b(?:divorce|alimony|judicial\s+separation|cruelty\s+by\s+husband|maintenance)\b/i, "((divorce & marriage) | (maintenance & alimony))"],
  [/\b(?:domestic\s+violence|dowry)\b/i, "((domestic <-> violence & aggrieved) | (dowry & prohibition))"],
  [/\b(?:workplace\s+harassment|sexual\s+harassment\s+at\s+work|posh)\b/i, "(sexual <-> harassment & workplace)"],
  [/\b(?:data\s+protection|personal\s+data|data\s+breach|dpdp)\b/i, "(personal <-> data & fiduciary)"],
  [/\b(?:right\s+to\s+information|rti\s+application|public\s+information\s+officer)\b/i, "(right <-> to <-> information | public <-> information <-> officer)"],
  [/\b(?:minimum\s+wages|unpaid\s+salary|salary\s+not\s+paid|gratuity|provident\s+fund)\b/i, "((minimum <-> wages) | (payment & gratuity) | (provident <-> fund))"],
  [/\b(?:drunk\s+driving|motor\s+accident|hit\s+and\s+run|driving\s+licence|challan)\b/i, "(motor <-> vehicle & (driving | drunken | accident | licence))"],
  [/\b(?:contract\s+breach|breach\s+of\s+contract|liquidated\s+damages|specific\s+performance)\b/i, "(contract & (breach | damages | performance))"],
  [/\b(?:arbitration|arbitral\s+award)\b/i, "(arbitration & arbitral <-> award)"],
  [/\b(?:tenant|landlord|eviction|lease\s+agreement|security\s+deposit)\b/i, "(lease & (lessor | lessee | immovable <-> property))"],
  [/\b(?:senior\s+citizen|maintenance\s+of\s+parents)\b/i, "(senior <-> citizen & maintenance)"],
  [/\b(?:disability|disabilities|persons\s+with\s+disabilities)\b/i, "(benchmark <-> disability | persons <-> with <-> disabilities)"],
  [/\b(?:legal\s+aid|free\s+lawyer|lok\s+adalat)\b/i, "(legal <-> services <-> authority | lok <-> adalat)"],
  [/\b(?:child\s+sexual|pocso)\b/i, "(child & sexual <-> assault)"],
  [/\b(?:narcotic|ndps|ganja|cannabis|drug\s+possession)\b/i, "(narcotic & psychotropic)"],
  [/\b(?:cyber|hacking|unauthorized\s+access|identity\s+theft|data\s+theft|computer\s+system)\b/i, "(computer <-> resource & (unauthorized | damage | dishonest))"],
];

/**
 * Builds a safe Postgres tsquery expression for public.search_law().
 * Returns empty string if no meaningful tokens exist.
 */
export function buildFtsQuery(question) {
  if (typeof question !== "string" || !question.trim()) return "";
  const q = question.toLowerCase().trim();
  const clauses = [];

  for (const [re, expr] of CONCEPT_EXPANSIONS) {
    if (re.test(q)) clauses.push(expr);
  }

  // Extract clean ASCII alphanumeric tokens (avoid Postgres tsquery syntax chars)
  const rawTokens = q.match(/[a-z]{3,}/g) || [];
  const words = [];
  for (const w of rawTokens) {
    if (FTS_STOP.has(w)) continue;
    if (!words.includes(w)) words.push(w);
    if (words.length >= 8) break;
  }

  if (clauses.length) {
    return [...new Set(clauses)].slice(0, 3).join(" | ");
  }

  if (!words.length) return "";
  if (words.length === 1) return words[0];
  // Use AND of the top 3 distinctive terms for fast, precise GIN index lookups
  return words.slice(0, 3).join(" & ");
}

function normalizeRemoteRow(row) {
  return {
    id: row.id,
    act: row.act_name,
    actFullName: row.act_full_name || row.act_name,
    actYear: row.act_year || null,
    number: String(row.section_number || ""),
    title: row.title || "Section " + row.section_number,
    text: row.text || "",
    url: row.url || row.act_url || "https://indiacode.gov.in",
    actUrl: row.act_url || null,
    rank: typeof row.rank === "number" ? row.rank : 0,
    source: "indiacode",
  };
}

/**
 * Queries Supabase Postgres full-text search (public.law_sections) using the anon/publishable key.
 * Returns { records, exact } and fails open to { records: [], exact: false } on error.
 */
export async function searchRemoteLaws(
  question,
  { limit = 6, fetchImpl = fetch, env = process.env, timeoutMs = FTS_TIMEOUT_MS } = {},
) {
  const { url, key } = supabasePublicConfig(env);
  const headers = {
    apikey: key,
    Authorization: "Bearer " + key,
    "Content-Type": "application/json",
  };

  try {
    // 1. Exact Act + Section lookup first
    const explicit = parseActSectionQuery(question);
    if (explicit) {
      const res = await fetchImpl(url + "/rest/v1/rpc/lookup_law_section", {
        method: "POST",
        headers,
        body: JSON.stringify({
          p_act_query: explicit.actQuery,
          p_section: explicit.section,
          lim: Math.min(limit, 4),
        }),
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (res.ok) {
        const rows = await res.json();
        if (Array.isArray(rows) && rows.length) {
          return { records: rows.map(normalizeRemoteRow), exact: true };
        }
      }
    }

    // 2. Full-text search
    const tsqExpr = buildFtsQuery(question);
    if (!tsqExpr) return { records: [], exact: false };

    const res = await fetchImpl(url + "/rest/v1/rpc/search_law", {
      method: "POST",
      headers,
      body: JSON.stringify({
        q: question.slice(0, 300),
        lim: limit,
        tsq_expr: tsqExpr,
      }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return { records: [], exact: false };
    const rows = await res.json();
    if (!Array.isArray(rows)) return { records: [], exact: false };
    return { records: rows.map(normalizeRemoteRow), exact: false };
  } catch {
    return { records: [], exact: false };
  }
}

export function formatRecordCiteLabel(record) {
  if (!record) return "";
  if (record.type === "web") return record.label || record.act || "";
  if (record.act === "CONST") return "Constitution Art. " + record.number;
  if (record.act === "BNS" || record.act === "BNSS" || record.act === "BSA") {
    return record.act + " s." + record.number;
  }
  return record.act + ", s." + record.number;
}

/**
 * Merges local 4-source results (BNS/BNSS/BSA/Constitution) with Supabase Central Acts results.
 * Ensures BNS/BNSS/BSA/Constitution exact & core criminal matches (like theft -> BNS s.303) stay #1,
 * while non-criminal/civil/IP/commercial/family/labour queries surface the right Central Acts.
 */
export function mergeLawResults({
  localExact = false,
  localRecords = [],
  localTopScore = 0,
  remoteExact = false,
  remoteRecords = [],
  limit = 5,
}) {
  const seen = new Set();
  const merged = [];
  const push = (r) => {
    if (!r || !r.id || seen.has(r.id) || merged.length >= limit) return;
    seen.add(r.id);
    merged.push(r);
  };

  // Case 1: Local exact lookup (e.g. "BNS s.303", "Article 21", "IPC 302")
  if (localExact && localRecords.length) {
    for (const r of localRecords) push(r);
    return { records: merged, weak: false };
  }

  // Case 2: Remote exact lookup (e.g. "NI Act s.138", "Trade Marks Act s.29")
  if (remoteExact && remoteRecords.length) {
    for (const r of remoteRecords) push(r);
    return { records: merged, weak: false };
  }

  const remoteTopRank = remoteRecords[0]?.rank || 0;

  // Case 3: Strong local match (e.g. theft -> BNS s.303 scores ~84, FIR/murder/bail score 25+)
  if (localTopScore >= 25 && localRecords.length) {
    for (const r of localRecords.slice(0, 3)) push(r);
    if (remoteTopRank >= 0.35) {
      for (const r of remoteRecords.slice(0, 2)) push(r);
    }
    return { records: merged, weak: false };
  }

  // Prefer substantive sections over giant "Definitions" sections unless user asks for definitions
  const orderedRemote = [...remoteRecords].sort((a, b) => {
    const aDef = /^definitions?\b/i.test(a.title || "") ? 1 : 0;
    const bDef = /^definitions?\b/i.test(b.title || "") ? 1 : 0;
    if (aDef !== bDef) return aDef - bDef;
    return (b.rank || 0) - (a.rank || 0);
  });

  // Case 4: Remote Central Acts have a clear match (e.g. Trade Marks, NI Act, Consumer, IT Act)
  if (remoteTopRank >= 0.12 && orderedRemote.length) {
    for (const r of orderedRemote.slice(0, 4)) push(r);
    if (localTopScore >= 15) {
      for (const r of localRecords.slice(0, 1)) push(r);
    }
    return { records: merged, weak: remoteTopRank < 0.18 };
  }

  // Case 5: Moderate local match
  if (localRecords.length && localTopScore >= 5) {
    for (const r of localRecords.slice(0, 3)) push(r);
    for (const r of remoteRecords.slice(0, 2)) push(r);
    return { records: merged, weak: localTopScore < 7 };
  }

  // Case 6: Weak or no matches -> combine whatever we have and mark weak=true for gov web search fallback
  for (const r of remoteRecords.slice(0, 3)) push(r);
  for (const r of localRecords.slice(0, 2)) push(r);
  return { records: merged, weak: true };
}

/**
 * Generalized citation extractor.
 * - Matches BNS/BNSS/BSA/Constitution citations (backward compatible).
 * - Matches generic Central Act citations against retrievedRecords (e.g. "Trade Marks Act, 1999, s.29",
 *   "Section 138 of the Negotiable Instruments Act", "NI Act s.138").
 * - Matches retrieved government web sources by hostname or title.
 */
export function extractCitedIds(answer, retrievedRecords = []) {
  if (typeof answer !== "string" || !answer) return [];
  const ids = [];

  // 1. Existing 4-source patterns
  const legacyRe =
    /\b(BNSS|BSA|BNS)\b\s*(?:s\.?|sections?|sec\.?|§)?\s*(\d{1,3})\b|\b(?:Constitution(?: of India)?\s*)?(?:Art\.|Arts\.|Articles?|Art)\s*(\d{1,3}[A-Z]{0,2})\b/gi;
  for (const m of answer.matchAll(legacyRe)) {
    if (m[1]) ids.push(m[1].toUpperCase() + ":" + m[2]);
    else if (m[3]) ids.push("CONST:" + m[3].toUpperCase());
  }

  if (!Array.isArray(retrievedRecords) || !retrievedRecords.length) return ids;

  const ansLower = answer.toLowerCase();

  for (const r of retrievedRecords) {
    if (!r || !r.id) continue;
    if (r.act === "BNS" || r.act === "BNSS" || r.act === "BSA" || r.act === "CONST") continue;

    if (r.type === "web") {
      const host = (r.act || "").toLowerCase();
      if (host && ansLower.includes(host)) ids.push(r.id);
      continue;
    }

    // Match Central Act record by act name (with or without year) + section number nearby
    const sec = String(r.number || "").trim();
    if (!sec) continue;
    const secEsc = sec.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const actBase = (r.act || "")
      .replace(/,?\s*(?:18|19|20)\d{2}$/, "")
      .replace(/^The\s+/i, "")
      .trim()
      .toLowerCase();

    // Check if the answer mentions the section number with s./section/§
    const secRe = new RegExp("(?:\\bs\\.?|\\bsec\\.?|\\bsections?|§)\\s*" + secEsc + "(?!\\d)", "i");
    if (!secRe.test(answer)) continue;

    // Check if the act name (or a known alias for it) appears in the answer
    let actMentioned = actBase.length >= 4 && ansLower.includes(actBase);
    if (!actMentioned) {
      // Check known short aliases (e.g. "NI Act" for Negotiable Instruments, "IT Act" for Information Technology)
      for (const [alias, canonical] of Object.entries(ACT_ALIASES)) {
        if (actBase.includes(canonical.toLowerCase()) && ansLower.includes(alias)) {
          actMentioned = true;
          break;
        }
      }
    }
    if (actMentioned) ids.push(r.id);
  }

  return [...new Set(ids)];
}
