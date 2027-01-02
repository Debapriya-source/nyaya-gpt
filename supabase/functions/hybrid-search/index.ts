import "jsr:@supabase/functions-js/edge-runtime.d.ts";

// Built-in Supabase Edge Runtime embedding model (Supabase/gte-small, 384 dims)
// @ts-ignore Supabase.ai is provided by the Supabase Edge Runtime
const session = new Supabase.ai.Session("gte-small");

const PUBLISHABLE_KEY = "sb_publishable_q6T5MGGhzoGJunib574LHw_Jr2KACrc";
const MAX_QUERY_CHARS = 500;
const MAX_BODY_BYTES = 4096;
const RATE_WINDOW_MS = 60_000;
const RATE_LIMIT = 60;
const rateBuckets = new Map<string, number[]>();

function isAuthorized(req: Request): boolean {
  const anonKey = Deno.env.get("SUPABASE_ANON_KEY") || "";
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") || "";
  const validKeys = new Set([PUBLISHABLE_KEY, anonKey, serviceKey].filter(Boolean));

  const apiKey = (req.headers.get("apikey") || "").trim();
  if (apiKey && validKeys.has(apiKey)) return true;

  const auth = (req.headers.get("authorization") || "").trim();
  const m = /^Bearer\s+(\S+)$/i.exec(auth);
  if (m && validKeys.has(m[1])) return true;

  return false;
}

function isRateLimited(ip: string): boolean {
  const now = Date.now();
  if (rateBuckets.size > 2000) rateBuckets.clear();
  const prev = (rateBuckets.get(ip) || []).filter((t) => now - t < RATE_WINDOW_MS);
  if (prev.length >= RATE_LIMIT) {
    rateBuckets.set(ip, prev);
    return true;
  }
  prev.push(now);
  rateBuckets.set(ip, prev);
  return false;
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
}

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return json({ error: "Method not allowed" }, 405);
  if (!isAuthorized(req)) return json({ error: "Unauthorized" }, 401);

  const ip =
    req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ||
    req.headers.get("cf-connecting-ip") ||
    "unknown";
  if (isRateLimited(ip)) return json({ error: "Rate limit exceeded" }, 429);

  let payload: Record<string, unknown>;
  try {
    const raw = await req.text();
    if (raw.length > MAX_BODY_BYTES) return json({ error: "Payload too large" }, 413);
    payload = JSON.parse(raw);
  } catch {
    return json({ error: "Invalid JSON" }, 400);
  }

  const rawQuery = typeof payload.query === "string" ? payload.query : "";
  const query = rawQuery.replace(/\s+/g, " ").trim().slice(0, MAX_QUERY_CHARS);
  if (!query) return json({ error: "Missing query" }, 400);

  const mode = payload.mode === "embed" ? "embed" : "search";

  const t0 = performance.now();
  let embedding: number[];
  try {
    const rawVec = await session.run(query, { mean_pool: true, normalize: true });
    embedding = Array.from(rawVec as ArrayLike<number>);
    if (!embedding.length || embedding.length !== 384) {
      return json({ error: "Unexpected embedding dimensions" }, 500);
    }
  } catch (err) {
    return json({ error: "Embedding failed", detail: String(err).slice(0, 200) }, 500);
  }
  const embedMs = Math.round(performance.now() - t0);

  if (mode === "embed") {
    return json({ embedding, dims: embedding.length, embedMs });
  }

  const limit = Math.max(1, Math.min(Number(payload.limit) || 10, 20));
  const tsqExpr = typeof payload.tsq_expr === "string" ? payload.tsq_expr.slice(0, 300) : null;
  const ftsWeight = typeof payload.full_text_weight === "number" ? payload.full_text_weight : 1.0;
  const semWeight = typeof payload.semantic_weight === "number" ? payload.semantic_weight : 1.0;
  const rrfK = typeof payload.rrf_k === "number" ? Math.max(1, Math.min(200, Math.round(payload.rrf_k))) : 50;

  const vecLiteral = "[" + embedding.map((v) => v.toFixed(6)).join(",") + "]";
  const supabaseUrl = Deno.env.get("SUPABASE_URL") || "https://jqffogzgwtxyshpdtwib.supabase.co";
  const anonKey = Deno.env.get("SUPABASE_ANON_KEY") || PUBLISHABLE_KEY;

  const t1 = performance.now();
  try {
    const rpcRes = await fetch(supabaseUrl + "/rest/v1/rpc/hybrid_search", {
      method: "POST",
      headers: {
        apikey: anonKey,
        Authorization: "Bearer " + anonKey,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        query_text: query,
        query_embedding: vecLiteral,
        tsq_expr: tsqExpr,
        match_count: limit,
        full_text_weight: ftsWeight,
        semantic_weight: semWeight,
        rrf_k: rrfK,
      }),
    });

    const dbMs = Math.round(performance.now() - t1);
    if (!rpcRes.ok) {
      const errText = await rpcRes.text();
      return json({ error: "RPC failed", status: rpcRes.status, detail: errText.slice(0, 300) }, 502);
    }
    const records = await rpcRes.json();
    return json({ records: Array.isArray(records) ? records : [], timing: { embedMs, dbMs } });
  } catch (err) {
    return json({ error: "DB request failed", detail: String(err).slice(0, 200) }, 502);
  }
});
