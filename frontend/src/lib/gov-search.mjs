import { isConsumerDeliveryDispute } from "./consumer-delivery.mjs";
// Fallback web search restricted strictly to whitelisted Indian government sites.
// Swappable provider interface (Tavily default; Brave supported).
// Clean no-op when no search API key is configured.

import { GOV_WHITELIST_DOMAINS, isWhitelistedUrl, hostnameOf } from "./gov-whitelist.mjs";
import { redactPII } from "./redact.mjs";
import { stripHtmlToText } from "./law-ingest.mjs";
import { claimSearchQuota } from "./gov-search-quota.mjs";

const SEARCH_TIMEOUT_MS = 6000;
const PAGE_FETCH_TIMEOUT_MS = 2500;
const MAX_RESULTS = 3;
const MAX_EXCERPT_CHARS = 2200;
const CACHE_TTL_MS = 10 * 60 * 1000;
const CACHE_MAX = 100;

const cache = new Map();
let braveBlockedUntil = 0;

export function clearGovSearchCache() {
  cache.clear();
  braveBlockedUntil = 0;
}

function nextUtcMonth() {
  const d = new Date();
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1);
}

function resetSeconds(res, index, fallback) {
  const raw = res.headers?.get?.("x-ratelimit-reset")?.split(",")[index]?.trim();
  const n = raw ? Number(raw) : NaN;
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

export function govSearchConfig(env = process.env) {
  const provider = (env.GOV_SEARCH_PROVIDER || "tavily").toLowerCase().trim();
  if (provider === "brave") {
    const apiKey = (env.BRAVE_API_KEY || "").trim();
    return { provider: "brave", apiKey, enabled: Boolean(apiKey) };
  }
  const apiKey = (env.TAVILY_API_KEY || "").trim();
  return { provider: "tavily", apiKey, enabled: Boolean(apiKey) };
}

async function tavilySearch(query, { apiKey, maxResults, fetchImpl, signal }) {
  const res = await fetchImpl("https://api.tavily.com/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      api_key: apiKey,
      query,
      search_depth: "basic",
      max_results: Math.min(maxResults + 2, 6),
      include_domains: [...GOV_WHITELIST_DOMAINS],
      include_raw_content: false,
      include_answer: false,
    }),
    signal,
  });
  if (!res.ok) throw new Error("Tavily HTTP " + res.status);
  const data = await res.json();
  const items = Array.isArray(data?.results) ? data.results : [];
  return items.map((r) => ({
    title: String(r?.title || "").trim(),
    url: String(r?.url || "").trim(),
    content: String(r?.content || "").trim(),
  }));
}

const TOPICS = [
  [/\b(?:insurance|irdai|policyholder|motor\s+claim|car\s+dent|bumper|own\s+damage|zero\s+dep|third\s+party|claim\s+reject|surveyor|cashless|health\s+insurance|life\s+insurance|policy\s+wording)\b/i, ["irdai.gov.in", "policyholder.gov.in", "consumerhelpline.gov.in", "indiacode.nic.in"]],
  [/\be[\s-]?da+khil|\be[\s-]?ja+g?riti|\bconsumer(?:s|'s)?\b|\bdefective\b|\brefund\b/i, ["edaakhil.nic.in", "consumerhelpline.gov.in", "india.gov.in", "nalsa.gov.in"]],
  [/\brbi\b|reserve bank|\bbank(?:s|ing)?\b|\blending\b|\bloans?\b|\bcredit\b|\bfema\b|\bupi\b|\bwallets?\b|\bkyc\b|\bpayments?\b|\bcurrency\b|\bnbfc\b/i, ["rbi.org.in", "sebi.gov.in", "pib.gov.in", "india.gov.in"]],
  [/\bsebi\b|\bsecurities\b|\bshares?\b|\bstocks?\b|\bmutual funds?\b|\binvest(?:or|ors|ment|ments)?\b|\bipo\b|\bcrypto\w*/i, ["sebi.gov.in", "rbi.org.in", "mca.gov.in", "pib.gov.in"]],
  [/\bconsumer\b/i, ["consumerhelpline.gov.in"]],
  [/\bcyber\w*|\bhack\w*|\bcert[\s-]?in\b|\bmalware\b|\bphishing\b|\bdata breach\b|\bcybersecurity\b/i, ["cert-in.org.in", "meity.gov.in", "mha.gov.in", "india.gov.in"]],
  [/\bsoftware\b|\bintermediar\w*|\bsocial media\b|\bpersonal data\b|\bprivacy\b|\bdigital\b|\binternet\b|\bonline\b|\bmeity\b|\bartificial intelligence\b|\bai\b|\bit rules\b|\bdomain\b/i, ["meity.gov.in", "cert-in.org.in", "ipindia.gov.in", "indiacode.gov.in"]],
  [/\btrade[\s-]?marks?\b|\bpatents?\b|\bcopyright\b|\bdesigns?\b|\bgeographical indication\b|\bintellectual property\b|\bpassing off\b/i, ["ipindia.gov.in", "indiacode.gov.in", "indiacode.nic.in"]],
  [/\bincome[\s-]?tax\b|\bitr\b|\btds\b|\btax(?:es|ation)?\b|\bgst\b|\bcustoms\b|\bexcise\b|\bcbic\b/i, ["incometax.gov.in", "cbic.gov.in", "india.gov.in", "pib.gov.in"]],
  [/\bcompan(?:y|ies)\b|\bllps?\b|\bincorporat\w*|\bdirectors?\b|\bmca\b|\binsolven\w*|\bstartup\b|\bbusiness registration\b/i, ["mca.gov.in", "sebi.gov.in", "india.gov.in", "indiacode.gov.in"]],
  [/\blabou?r\b|\bwages?\b|\bemployees?\b|\bemployers?\b|\bsalary\b|\bsalaries\b|\bgratuity\b|\bworkers?\b|\bworkplace\b|\bprovident fund\b|\bepf\b/i, ["labour.gov.in", "indiacode.gov.in", "india.gov.in", "nalsa.gov.in"]],
  [/\bwom[ae]n\b|\bchild(?:ren)?\b|\bdomestic violence\b|\bposh\b|\bmarriage\b|\bdivorce\b|\bsenior citizens?\b|\bdisabilit\w*/i, ["wcd.gov.in", "nalsa.gov.in", "indiacode.gov.in", "sci.gov.in"]],
  [/\blegal aid\b|\blawyer\b|\blok adalat\b|\bnalsa\b|\bfree legal\b/i, ["nalsa.gov.in", "doj.gov.in", "india.gov.in"]],
  [/\bpolice\b|\bfir\b|\bcriminal\b|\bcrime\b|\bpassport\b|\bvisa\b|\bcitizenship\b|\bforeigners?\b|\bprison\b|\bncrb\b|\bmha\b|\bhome ministry\b/i, ["mha.gov.in", "ncrb.gov.in", "indiacode.gov.in", "india.gov.in"]],
  [/\bsupreme court\b|\bhigh court\b|\bjudg(?:e)?ments?\b|\bcourts?\b|\bjudicia\w*|\bappeals?\b|\bcase status\b|\becourts\b/i, ["sci.gov.in", "ecourts.gov.in", "judgments.ecourts.gov.in", "doj.gov.in"]],
  [/\bscheme\w*|\byojana\b|\bsubsid\w*|\bpension\w*|\bscholarship\w*/i, ["myscheme.gov.in", "india.gov.in", "pib.gov.in"]],
  [/\bgazette\b|\bamended\b|\bamends?\b|\bamendments?\b|\bbill\b|\bnew act\b|\blegislat\w*|\bordinance\b/i, ["egazette.gov.in", "legislative.gov.in", "indiacode.gov.in", "pib.gov.in"]],
];

const DEFAULT_DOMAINS = ["indiacode.gov.in", "india.gov.in", "pib.gov.in", "legislative.gov.in", "sci.gov.in"];

function topicDomains(query) {
  if (isConsumerDeliveryDispute(query)) {
    const consumerDomains = ["consumerhelpline.gov.in", "edaakhil.nic.in", "india.gov.in", "nalsa.gov.in"].filter((d) =>
      GOV_WHITELIST_DOMAINS.includes(d),
    );
    if (consumerDomains.length) return consumerDomains;
  }
  // A question that names one regulator is best searched on that regulator's site.
  const named = [
    [/\brbi\b|\breserve bank\b/i, "rbi.org.in"],
    [/\bsebi\b/i, "sebi.gov.in"],
    [/\bcert[\s-]?in\b/i, "cert-in.org.in"],
    [/\birdai\b|\bpolicyholder\b/i, "irdai.gov.in"],
  ].filter(([re]) => re.test(query)).map(([, d]) => d);
  if (named.length === 1 && GOV_WHITELIST_DOMAINS.includes(named[0])) return named;
  if (/\be[\s-]?(?:da+khil|ja+g?riti)/i.test(query))
    return ["edaakhil.nic.in", "consumerhelpline.gov.in", "india.gov.in"];
  const matched = TOPICS.filter(([re]) => re.test(query)).map(([, domains]) => domains);
  if (!matched.length) return [...DEFAULT_DOMAINS];
  const out = [];
  // Take the most relevant domain from every matching topic before adding more.
  const groups = matched.slice(0, 3);
  for (let i = 0; i < 5 && out.length < 6; i++)
    for (const g of groups)
      if (g[i] && GOV_WHITELIST_DOMAINS.includes(g[i]) && !out.includes(g[i]) && out.length < 6)
        out.push(g[i]);
  return out;
}

const FILLER = new Set("say said a an the is are was were be what which who how why when where did does do do can could would should will i me my we you your please tell explain about there in of on to for and or it this that".split(" "));

// Brave allows at most 400 characters and 50 words. Use one request with topic-specific sites.
export function buildBraveQuery(redactedQuery) {
  const domains = topicDomains(redactedQuery).filter((d) => GOV_WHITELIST_DOMAINS.includes(d));
  const filter = domains.length === 1
    ? "site:" + domains[0]
    : "(" + domains.map((d) => "site:" + d).join(" OR ") + ")";
  let cleaned = String(redactedQuery || "")
    .replace(/\[[A-Z][A-Z _-]*\]/g, " ")
    .replace(/(?:https?:\/\/|www\.)\S+/gi, " ")
    .replace(/[^\p{L}\p{N}\s'-]/gu, " ");
  const words = cleaned.split(/\s+/).filter(Boolean)
    .filter((w) => !FILLER.has(w.toLowerCase()));
  const maxChars = 380 - filter.length - 1;
  const maxWords = 48 - filter.split(/\s+/).length;
  const kept = [];
  for (const w of words) {
    if (kept.length >= maxWords) break;
    if ([...kept, w].join(" ").length > maxChars) break;
    kept.push(w);
  }
  return (kept.join(" ") || "Indian law") + " " + filter;
}

// Regulatory guidance and online portals are often absent from the statute corpus,
// even when the underlying statute is retrieved with a high score.
export function needsOfficialGuidance(question, records) {
  const q = String(question || "").toLowerCase();
  const corpus = records.map((r) => [r.act, r.title, r.text].join(" ")).join("\n").toLowerCase();
  if (/\be[\s-]?(?:da+khil|ja+g?riti)/.test(q)) return !/da+khil|ja+g?riti/.test(corpus);
  if (/\b(?:online portal|government portal|e-?filing|e-?courts?|national consumer helpline)\b/.test(q))
    return !/\b(?:portal|e-?filing|e-?courts?|consumer helpline)\b/.test(corpus);

  const regulators = [
    [/\brbi\b|\breserve bank\b/, /\brbi\b|\breserve bank\b/],
    [/\bsebi\b/, /\bsebi\b|\bsecurities and exchange board\b/],
    [/\bcert[\s-]?in\b/, /\bcert[\s-]?in\b/],
    [/\bmeity\b/, /\bmeity\b/],
    [/\bcbic\b/, /\bcbic\b|\bcentral board of indirect taxes\b/],
    [/\bmca\b|\bministry of corporate affairs\b/, /\bmca\b|\bministry of corporate affairs\b/],
  ];
  for (const [asked, present] of regulators) {
    if (!asked.test(q)) continue;
    const substantive = q.match(/[a-z]{4,}/g) || [];
    const missing = substantive.filter((w) =>
      !FILLER.has(w) &&
      !/^(?:rbi|sebi|reserve|bank|india|indian|guidelines?|circulars?|rules?|current|latest|said|says?|directions?|notifications?|about|what|tell|explain|regarding|does|under|with|from|that|this|have)$/.test(w) &&
      !corpus.includes(w));
    if (!present.test(corpus) || missing.length >= 2) return true;
  }
  const guidance = /\b(?:circulars?|master directions?|advisories|advisory|guidelines?|notifications?|gazette)\b/.test(q);
  if (guidance) {
    const words = [...new Set((q.match(/[a-z]{4,}/g) || []).filter((w) =>
      !FILLER.has(w) && !/^(?:current|latest|recent|recently|government|official|circulars?|master|directions?|advisory|guidelines?|notifications?|india|indian|what|regarding|under|tell|explain|issued|new)$/.test(w)))];
    if (words.length && words.filter((w) => !corpus.includes(w)).length / words.length >= 0.5) return true;
  }
  return false;
}

async function braveSearch(query, { apiKey, fetchImpl, signal }) {
  const params = new URLSearchParams({
    q: buildBraveQuery(query),
    count: "10",
    country: "IN",
    search_lang: "en",
    extra_snippets: "true",
  });
  const res = await fetchImpl("https://api.search.brave.com/res/v1/web/search?" + params.toString(), {
    headers: { Accept: "application/json", "X-Subscription-Token": apiKey },
    signal,
  });
  if (res.status === 402 || res.status === 429) {
    let code = "";
    try {
      code = (await res.json())?.error?.code || "";
    } catch {}
    const until =
      code === "QUOTA_LIMITED" || code === "USAGE_LIMIT_EXCEEDED"
        ? nextUtcMonth()
        : res.status === 402
          ? Date.now() + 15 * 60 * 1000
          : Date.now() + Math.max(1, resetSeconds(res, 0, 1)) * 1000;
    braveBlockedUntil = Math.max(braveBlockedUntil, until);
    const err = new Error("Brave HTTP " + res.status);
    err.providerLimited = true;
    throw err;
  }
  if (!res.ok) throw new Error("Brave HTTP " + res.status);

  // A monthly limit of 0 means Brave has no monthly request limit.
  const monthLimit = Number(res.headers?.get?.("x-ratelimit-limit")?.split(",")[1]);
  const remaining = res.headers?.get?.("x-ratelimit-remaining")?.split(",")[1]?.trim();
  if (monthLimit > 0 && remaining !== undefined && remaining !== "" && Number(remaining) <= 0) {
    braveBlockedUntil = Math.max(
      braveBlockedUntil,
      Date.now() + resetSeconds(res, 1, Math.ceil((nextUtcMonth() - Date.now()) / 1000)) * 1000,
    );
  }
  const data = await res.json();
  const items = Array.isArray(data?.web?.results) ? data.web.results : [];
  return items.map((r) => ({
    title: stripHtmlToText(String(r?.title || "")),
    url: String(r?.url || "").trim(),
    content: [...new Set([r?.description, ...(Array.isArray(r?.extra_snippets) ? r.extra_snippets : [])]
      .filter((x) => typeof x === "string" && x.trim())
      .map((x) => stripHtmlToText(x)))].join("\n").slice(0, MAX_EXCERPT_CHARS),
  }));
}

const MAX_PAGE_BYTES = 300000;

async function readCapped(res) {
  if (!res.body) return "";
  const reader = res.body.getReader();
  const chunks = [];
  let size = 0;
  try {
    while (size < MAX_PAGE_BYTES) {
      const { done, value } = await reader.read();
      if (done) break;
      const part = value.subarray(0, MAX_PAGE_BYTES - size);
      chunks.push(part);
      size += part.byteLength;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

// Extract the passages containing the most query terms, skipping page navigation.
function relevantPassage(text, query) {
  if (text.length <= MAX_EXCERPT_CHARS) return text;
  const words = [...new Set((query.toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) || []).filter((w) => !FILLER.has(w)))];
  let best = 0;
  let bestScore = -1;
  for (let i = 0; i < text.length; i += 300) {
    const window = text.slice(i, i + 1600).toLowerCase();
    let score = 0;
    for (const w of words) if (window.includes(w)) score++;
    if (score > bestScore) {
      bestScore = score;
      best = i;
    }
  }
  return text.slice(best, best + 1600).trim();
}

async function fetchSnippetFallback(url, fetchImpl, query = "") {
  if (!isWhitelistedUrl(url)) return "";
  const signal = AbortSignal.timeout(PAGE_FETCH_TIMEOUT_MS);
  try {
    let current = url;
    for (let hop = 0; hop <= 3; hop++) {
      const res = await fetchImpl(current, {
        headers: {
          "User-Agent": "NyayaGPT-GovSearch/1.0 (+https://nyayagpt.debapriyadas.com)",
          Accept: "text/html,text/plain;q=0.9",
        },
        // Check every redirect before contacting its destination.
        redirect: "manual",
        signal,
      });
      if (res.status >= 300 && res.status < 400) {
        await res.body?.cancel().catch(() => {});
        const location = res.headers?.get?.("location");
        if (!location) return "";
        const next = new URL(location, current).href;
        if (!isWhitelistedUrl(next)) return "";
        current = next;
        continue;
      }
      if (!res.ok) {
        await res.body?.cancel().catch(() => {});
        return "";
      }
      const ct = (res.headers?.get?.("content-type") || "").toLowerCase();
      if (ct && !ct.includes("text/html") && !ct.includes("text/plain")) {
        await res.body?.cancel().catch(() => {});
        return "";
      }
      const html = (await readCapped(res)).replace(/<(nav|header|footer|noscript|svg)\b[^>]*>[\s\S]*?<\/\1>/gi, " ");
      return relevantPassage(stripHtmlToText(html), query);
    }
  } catch {
    return "";
  }
  return "";
}

/**
 * Run a single whitelisted Indian government web search for a user question.
 * - Redacts PII before sending to provider.
 * - Rejects any non-whitelisted URLs even if returned by the provider.
 * - No-ops cleanly when no API key is set.
 */
export async function searchGovWeb(
  rawQuery,
  {
    env = process.env,
    fetchImpl = fetch,
    maxResults = MAX_RESULTS,
    timeoutMs = SEARCH_TIMEOUT_MS,
    fetchPages = false,
    ip = "unknown",
    quotaTimeoutMs = 3000,
  } = {},
) {
  const cfg = govSearchConfig(env);
  if (!cfg.enabled) {
    return { enabled: false, results: [], reason: "no-key", redactedQuery: "" };
  }

  const redacted = redactPII(String(rawQuery || "").trim()).text.slice(0, 300).trim();
  if (!redacted) {
    return { enabled: true, results: [], reason: "empty", redactedQuery: "" };
  }

  const cacheKey = cfg.provider + ":" + redacted.toLowerCase();
  const cached = cache.get(cacheKey);
  if (cached && Date.now() - cached.ts < CACHE_TTL_MS) {
    return { ...cached.value, cached: true };
  }

  try {
    if (cfg.provider === "brave" && Date.now() < braveBlockedUntil) {
      console.warn("Government search skipped: provider-limit");
      return { enabled: true, results: [], reason: "provider-limit", redactedQuery: redacted };
    }
    const quota = await claimSearchQuota({ env, fetchImpl, ip, timeoutMs: quotaTimeoutMs });
    if (!quota.allowed) {
      console.warn("Government search skipped: " + quota.reason);
      return { enabled: true, results: [], reason: quota.reason, redactedQuery: redacted };
    }
    // Another request may have received a provider limit while this claim was pending.
    if (cfg.provider === "brave" && Date.now() < braveBlockedUntil) {
      console.warn("Government search skipped: provider-limit");
      return { enabled: true, results: [], reason: "provider-limit", redactedQuery: redacted };
    }
    const signal = AbortSignal.timeout(timeoutMs);
    const rawItems =
      cfg.provider === "brave"
        ? await braveSearch(redacted, { apiKey: cfg.apiKey, maxResults, fetchImpl, signal })
        : await tavilySearch(redacted, { apiKey: cfg.apiKey, maxResults, fetchImpl, signal });

    // Strictly enforce whitelist on every returned URL
    const allowed = [];
    const seenUrls = new Set();
    for (const item of rawItems) {
      if (!item?.url || !isWhitelistedUrl(item.url)) continue;
      if (seenUrls.has(item.url)) continue;
      seenUrls.add(item.url);
      allowed.push(item);
      if (allowed.length >= maxResults) break;
    }

    const enriched = await Promise.all(
      allowed.map(async (item, idx) => {
        let text = (item.content || "").slice(0, MAX_EXCERPT_CHARS).trim();
        if (fetchPages && !/\.pdf(?:$|[?#])/i.test(item.url)) {
          const fetched = await fetchSnippetFallback(item.url, fetchImpl, redacted);
          if (fetched && fetched.length >= 100) {
            text = [text, fetched].filter(Boolean).join("\n\n").slice(0, MAX_EXCERPT_CHARS * 2);
          }
        }
        const host = hostnameOf(item.url);
        const title = item.title || host;
        return {
          id: "WEB:" + (idx + 1),
          type: "web",
          act: host,
          actFullName: host,
          number: "",
          title,
          text,
          url: item.url,
          label: host,
          source: "gov-web",
        };
      }),
    );

    const results = enriched.filter((r) => r.text.length > 0);
    const value = { enabled: true, results, reason: results.length ? "ok" : "empty", redactedQuery: redacted };

    if (cache.size >= CACHE_MAX) {
      const oldest = cache.keys().next().value;
      if (oldest) cache.delete(oldest);
    }
    cache.set(cacheKey, { ts: Date.now(), value });
    return value;
  } catch (err) {
    if (err?.providerLimited) {
      console.warn("Government search skipped: provider-limit");
      return { enabled: true, results: [], reason: "provider-limit", redactedQuery: redacted };
    }
    return {
      enabled: true,
      results: [],
      reason: "error",
      error: err?.message || "search failed",
      redactedQuery: redacted,
    };
  }
}
