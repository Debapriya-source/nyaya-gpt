// Shared quota for paid web searches. Any error prevents the search.
import { createHash } from "node:crypto";
import { supabasePublicConfig } from "./supabase-server.mjs";

function cap(value, fallback) {
  if (value === undefined || value === null || String(value).trim() === "") return fallback;
  const s = String(value).trim();
  if (!/^\d+$/.test(s)) return 0;
  const n = Number(s);
  return Number.isSafeInteger(n) && n <= 2147483647 ? n : 0;
}

export function searchCaps(env = process.env) {
  return {
    monthly: cap(env.GOV_SEARCH_MONTHLY_CAP, 900),
    daily: cap(env.GOV_SEARCH_DAILY_CAP, 30),
  };
}

export async function claimSearchQuota({ env = process.env, fetchImpl = fetch, ip = "unknown", timeoutMs = 3000 } = {}) {
  const { monthly, daily } = searchCaps(env);
  if (!monthly || !daily) return { allowed: false, reason: "quota" };
  const controller = new AbortController();
  let timer;
  try {
    const { url, key } = supabasePublicConfig(env);
    const client = createHash("sha256")
      .update("nyaya-gov-search:" + String(ip || "unknown"))
      .digest("hex");
    const headers = { apikey: key, "Content-Type": "application/json" };
    if (!key.startsWith("sb_")) headers.Authorization = "Bearer " + key;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => {
        controller.abort();
        reject(new Error("quota timeout"));
      }, timeoutMs);
    });
    const claim = (async () => {
      const res = await fetchImpl(url + "/rest/v1/rpc/claim_search_quota", {
        method: "POST",
        headers,
        body: JSON.stringify({ p_client: client, p_monthly_cap: monthly, p_daily_cap: daily }),
        cache: "no-store",
        signal: controller.signal,
      });
      if (!res.ok) throw new Error("quota unavailable");
      const data = await res.json();
      if (data === true) return { allowed: true, reason: "ok" };
      if (data === false) return { allowed: false, reason: "quota" };
      throw new Error("invalid quota response");
    })();
    return await Promise.race([claim, timeout]);
  } catch {
    return { allowed: false, reason: "quota-unavailable" };
  } finally {
    clearTimeout(timer);
  }
}
