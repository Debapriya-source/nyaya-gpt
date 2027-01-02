import { createHash } from "node:crypto";
import {
  supabasePublicConfig,
  verifySupabaseUser,
  userTokenFrom,
} from "./supabase-server.mjs";
import { guestOriginAllowed } from "./origin.mjs";

export const MAX_FEEDBACK = 2000;
export const FEEDBACK_LIMIT = 5;
export const FEEDBACK_WINDOW = 10 * 60 * 1000;
const MAX_BODY = 16384;
const PAGES = ["ask", "schemes", "my-matters"];
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function validateFeedback(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload))
    return { error: "Send your feedback as an object." };
  const { rating, message, contact_email: email, page } = payload;

  if (rating != null && (!Number.isInteger(rating) || rating < 1 || rating > 5))
    return { error: "Choose a rating from 1 to 5 stars." };
  if (message != null && typeof message !== "string")
    return { error: "Your feedback must be text." };
  if (email != null && typeof email !== "string")
    return { error: "Enter a valid email address." };
  if (page != null && !PAGES.includes(page))
    return { error: "Unknown page." };

  const text = (message ?? "").trim();
  if (text.length > MAX_FEEDBACK)
    return { error: "Feedback can be at most 2,000 characters." };
  if (/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(text))
    return { error: "Your feedback contains unsupported characters." };
  if (rating == null && !text)
    return { error: "Choose a star rating or write a message." };

  const contact = (email ?? "").trim();
  if (contact && (contact.length > 254 || !EMAIL.test(contact)))
    return { error: "Enter a valid email address or leave it blank." };

  return {
    value: {
      rating: rating ?? null,
      message: text || null,
      contact_email: contact || null,
      page: page ?? null,
    },
  };
}

async function readLimited(request) {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_BODY) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

const reply = (body, status = 200, extra = {}) =>
  Response.json(body, {
    status,
    headers: { "Cache-Control": "no-store", ...extra },
  });

export function createFeedbackHandler({
  fetchImpl = (...args) => fetch(...args),
  env = process.env,
  now = () => Date.now(),
} = {}) {
  // Best-effort per-instance limit, like /api/answer.
  const hits = new Map();

  function limited(ip) {
    const time = now();
    if (hits.size > 5000)
      for (const [key, times] of hits)
        if (!times.some((t) => time - t < FEEDBACK_WINDOW)) hits.delete(key);
    const recent = (hits.get(ip) || []).filter((t) => time - t < FEEDBACK_WINDOW);
    if (recent.length >= FEEDBACK_LIMIT) {
      hits.set(ip, recent);
      return Math.max(1, Math.ceil((recent[0] + FEEDBACK_WINDOW - time) / 1000));
    }
    recent.push(time);
    hits.set(ip, recent);
    return 0;
  }

  return async function handle(request) {
    if (!guestOriginAllowed(request.headers))
      return reply({ error: "Please send feedback from the NyayaGPT app." }, 403);
    if (!request.headers.get("content-type")?.toLowerCase().includes("application/json"))
      return reply({ error: "Send your feedback as JSON." }, 400);

    const ip =
      request.headers.get("x-forwarded-for")?.split(",")[0].trim() ||
      request.headers.get("x-real-ip") ||
      "unknown";
    const wait = limited(ip);
    if (wait)
      return reply(
        { error: "You've sent several feedback requests. Please try again in a few minutes." },
        429,
        { "Retry-After": String(wait) },
      );

    let payload;
    try {
      const raw = await readLimited(request);
      if (raw === null) return reply({ error: "Your feedback is too long." }, 413);
      payload = JSON.parse(raw);
    } catch {
      return reply({ error: "Could not read your feedback." }, 400);
    }
    const checked = validateFeedback(payload);
    if (checked.error) return reply({ error: checked.error }, 400);

    // A supplied session must be valid; never trust a user id from the body.
    const suppliedAuth = request.headers.has("x-supabase-authorization");
    const token = suppliedAuth ? userTokenFrom(request.headers) : null;
    let userId = null;
    if (suppliedAuth) {
      userId = token ? await verifySupabaseUser(token, { fetchImpl, env }) : null;
      if (!userId)
        return reply(
          {
            error: "Your sign-in has expired. Sign in again, or send this feedback as a guest.",
            code: "session_expired",
          },
          401,
        );
    }

    const ua = Array.from(
      (request.headers.get("user-agent") || "").replace(/[\u0000-\u001F\u007F]/g, ""),
    )
      .slice(0, 300)
      .join("");
    const row = {
      user_id: userId,
      rating: checked.value.rating,
      message: checked.value.message,
      contact_email: userId ? null : checked.value.contact_email,
      page: checked.value.page,
      user_agent: ua || null,
      app_version: (env.VERCEL_GIT_COMMIT_SHA || env.GIT_COMMIT || "3.0.0").slice(0, 64),
    };

    const { url, key } = supabasePublicConfig(env);
    const headers = {
      apikey: key,
      "Content-Type": "application/json",
      // The table is insert-only: never ask for the inserted row back.
      Prefer: "return=minimal",
      // The database enforces a shared per-client limit across serverless instances.
      "X-Nyaya-Feedback-Client": createHash("sha256")
        .update("nyaya-feedback:" + ip)
        .digest("hex"),
    };
    if (token) headers.Authorization = "Bearer " + token;
    else if (!key.startsWith("sb_")) headers.Authorization = "Bearer " + key;

    try {
      const saved = await fetchImpl(url + "/rest/v1/feedback", {
        method: "POST",
        headers,
        body: JSON.stringify(row),
        cache: "no-store",
        signal: AbortSignal.timeout(6000),
      });
      if (!saved.ok) {
        const failure = await saved.json().catch(() => null);
        if (failure?.message === "feedback_rate_limited")
          return reply(
            { error: "You've sent several feedback requests. Please try again in a few minutes." },
            429,
            { "Retry-After": "600" },
          );
        throw new Error("insert failed");
      }
    } catch {
      return reply(
        { error: "We couldn't save your feedback. Please try again." },
        502,
      );
    }
    return reply({ ok: true }, 201);
  };
}
