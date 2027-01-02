import { redactText } from "./redact.mjs";
import { supabasePublicConfig } from "./supabase-server.mjs";

export const MEMORY_CATEGORIES = ["state", "occupation", "matter", "preference", "context"];
export const MAX_MEMORY_ITEMS = 25;
const MAX_NEW_PER_TURN = 3;
const SENSITIVE_RE =
  /\b(?:aadhaar|aadhar|pan\s*card|passport|password|otp|cvv|pin\s*code|account\s*no|ifsc|credit\s*card|debit\s*card)\b|\[(?:PHONE|AADHAAR|EMAIL|PAN|IFSC|CARD|ACCOUNT|NAME)\]/i;

export function validateMemoryFacts(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  const seen = new Set();
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const category = MEMORY_CATEGORIES.includes(item.category) ? item.category : "context";
    const cleaned = redactText(String(item.content || "").replace(/\s+/g, " ").trim());
    if (cleaned.length < 4 || cleaned.length > 220) continue;
    if (SENSITIVE_RE.test(cleaned)) continue;
    const key = (category + ":" + cleaned.toLowerCase()).slice(0, 120);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ category, content: cleaned });
    if (out.length >= MAX_NEW_PER_TURN) break;
  }
  return out;
}

export function formatUserMemoryForPrompt(items) {
  if (!Array.isArray(items) || !items.length) return "";
  const lines = items
    .filter((i) => i && typeof i.content === "string" && i.content.trim())
    .slice(0, 12)
    .map((i) => "- [" + (MEMORY_CATEGORIES.includes(i.category) ? i.category : "context") + "] " + i.content.trim().slice(0, 220));
  if (!lines.length) return "";
  return (
    "Background remembered from this user's earlier chats (use only when relevant to the current question; do not repeat verbatim unless asked):\n" +
    lines.join("\n")
  );
}

/**
 * Fetches cross-chat memory for a verified signed-in user via PostgREST + RLS.
 * Returns [] if memory is disabled, token missing, or on any error.
 */
export async function fetchUserMemoryServer(token, { fetchImpl = fetch, env = process.env } = {}) {
  if (!token) return [];
  const { url, key } = supabasePublicConfig(env);
  const headers = {
    apikey: key,
    Authorization: "Bearer " + token,
    Accept: "application/json",
  };
  try {
    const [profRes, memRes] = await Promise.all([
      fetchImpl(url + "/rest/v1/profiles?select=memory_enabled&limit=1", {
        headers,
        cache: "no-store",
        signal: AbortSignal.timeout(2500),
      }),
      fetchImpl(url + "/rest/v1/user_memory?select=id,category,content,updated_at&order=updated_at.desc&limit=12", {
        headers,
        cache: "no-store",
        signal: AbortSignal.timeout(2500),
      }),
    ]);
    if (profRes.ok) {
      const profRows = await profRes.json();
      if (Array.isArray(profRows) && profRows[0] && profRows[0].memory_enabled === false) {
        return [];
      }
    }
    if (!memRes.ok) return [];
    const rows = await memRes.json();
    return Array.isArray(rows) ? rows : [];
  } catch {
    return [];
  }
}
