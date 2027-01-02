// Server-side verification of a Supabase access token.
// Uses the public project URL and publishable key; no service key is needed.

const OFFICIAL_URL = "https://jqffogzgwtxyshpdtwib.supabase.co";
const OFFICIAL_KEY = "sb_publishable_q6T5MGGhzoGJunib574LHw_Jr2KACrc";

export function supabasePublicConfig(env = process.env) {
  const url = env.SUPABASE_URL || env.NEXT_PUBLIC_SUPABASE_URL || OFFICIAL_URL;
  const key =
    env.SUPABASE_PUBLISHABLE_KEY ||
    env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ||
    env.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
    OFFICIAL_KEY;
  return { url: url.replace(/\/+$/, ""), key };
}

const JWT = /^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/;

// Returns the user id when the token belongs to a signed-in Supabase user, else null.
export async function verifySupabaseUser(token, { fetchImpl = fetch, env = process.env } = {}) {
  if (typeof token !== "string" || token.length > 4096 || !JWT.test(token)) return null;
  const { url, key } = supabasePublicConfig(env);
  try {
    const res = await fetchImpl(url + "/auth/v1/user", {
      headers: { apikey: key, Authorization: "Bearer " + token },
      cache: "no-store",
      signal: AbortSignal.timeout(4000),
    });
    if (!res.ok) return null;
    const user = await res.json();
    return typeof user?.id === "string" && user.id ? user.id : null;
  } catch {
    return null;
  }
}

// The signed-in user's token, sent separately so the pilot access code header keeps working.
export function userTokenFrom(headers) {
  const value = headers.get("x-supabase-authorization") || "";
  const m = /^Bearer\s+(\S+)$/i.exec(value.trim());
  return m ? m[1] : null;
}
