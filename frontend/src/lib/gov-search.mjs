// Fallback web search restricted strictly to whitelisted Indian government sites.
// Swappable provider interface (Tavily default; Brave supported).
// Clean no-op when no search API key is configured.

import { GOV_WHITELIST_DOMAINS, isWhitelistedUrl, hostnameOf } from "./gov-whitelist.mjs";
import { redactPII } from "./redact.mjs";
import { stripHtmlToText } from "./law-ingest.mjs";

const SEARCH_TIMEOUT_MS = 6000;
const PAGE_FETCH_TIMEOUT_MS = 2500;
const MAX_RESULTS = 3;
const MAX_EXCERPT_CHARS = 2200;
const CACHE_TTL_MS = 10 * 60 * 1000;
const CACHE_MAX = 100;

const cache = new Map();

export function clearGovSearchCache() {
  cache.clear();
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

async function braveSearch(query, { apiKey, maxResults, fetchImpl, signal }) {
  // Brave does not support 28 site: clauses in one query cleanly; use top legal gov sites
  const siteFilter = "(site:indiacode.gov.in OR site:indiacode.nic.in OR site:sci.gov.in OR site:ipindia.gov.in OR site:meity.gov.in OR site:india.gov.in OR site:prsindia.org)";
  const params = new URLSearchParams({
    q: query + " " + siteFilter,
    count: String(Math.min(maxResults + 2, 6)),
    country: "IN",
  });
  const res = await fetchImpl("https://api.search.brave.com/res/v1/web/search?" + params.toString(), {
    headers: { Accept: "application/json", "X-Subscription-Token": apiKey },
    signal,
  });
  if (!res.ok) throw new Error("Brave HTTP " + res.status);
  const data = await res.json();
  const items = Array.isArray(data?.web?.results) ? data.web.results : [];
  return items.map((r) => ({
    title: String(r?.title || "").trim(),
    url: String(r?.url || "").trim(),
    content: String(r?.description || "").trim(),
  }));
}

async function fetchSnippetFallback(url, fetchImpl) {
  if (!isWhitelistedUrl(url)) return "";
  try {
    const res = await fetchImpl(url, {
      headers: {
        "User-Agent": "NyayaGPT-GovSearch/1.0 (+https://nyayagpt.debapriyadas.com)",
        Accept: "text/html,text/plain;q=0.9",
      },
      redirect: "follow",
      signal: AbortSignal.timeout(PAGE_FETCH_TIMEOUT_MS),
    });
    if (!res.ok) return "";
    // Verify final redirected URL is still whitelisted!
    if (res.url && !isWhitelistedUrl(res.url)) return "";
    const ct = (res.headers?.get?.("content-type") || "").toLowerCase();
    if (ct && !ct.includes("text/html") && !ct.includes("text/plain")) return "";
    const html = (await res.text()).slice(0, 120000);
    return stripHtmlToText(html).slice(0, MAX_EXCERPT_CHARS);
  } catch {
    return "";
  }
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
        if (fetchPages && text.length < 250) {
          const fetched = await fetchSnippetFallback(item.url, fetchImpl);
          if (fetched.length > text.length) text = fetched;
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
    return {
      enabled: true,
      results: [],
      reason: "error",
      error: err?.message || "search failed",
      redactedQuery: redacted,
    };
  }
}
