import "./jsx-hooks.mjs";
import { register } from "node:module";
register("./jsx-hooks.mjs", import.meta.url);

import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import { validateFeedback, createFeedbackHandler, FEEDBACK_WINDOW } from "../src/lib/feedback.mjs";

const dom = new JSDOM("<!doctype html><html><body></body></html>", { url: "http://localhost/" });
for (const key of ["window", "document", "navigator", "HTMLElement", "Node", "MutationObserver", "getComputedStyle"]) {
  if (dom.window[key] === undefined) continue;
  try { globalThis[key] = dom.window[key]; }
  catch { Object.defineProperty(globalThis, key, { value: dom.window[key], configurable: true }); }
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
const { createElement } = await import("react");
const { render, cleanup, act } = await import("@testing-library/react");
const { default: FeedbackDialog } = await import("../src/components/Feedback.jsx");
const { AccountControls } = await import("../src/components/Profile.jsx");
test.afterEach(() => cleanup());

const ORIGIN = "https://nyayagpt.debapriyadas.com";
const USER = "11111111-1111-4111-8111-111111111111";
const TOKEN = "aaa.bbb.ccc";

function setup({ fail = false } = {}) {
  const calls = [];
  let time = 1000000;
  const handler = createFeedbackHandler({
    env: { SUPABASE_URL: "https://example.supabase.co", SUPABASE_PUBLISHABLE_KEY: "sb_publishable_test", VERCEL_GIT_COMMIT_SHA: "abc123" },
    now: () => time,
    fetchImpl: async (url, options) => {
      calls.push({ url, options });
      if (url.endsWith("/auth/v1/user")) {
        return options.headers.Authorization === "Bearer " + TOKEN
          ? Response.json({ id: USER })
          : Response.json({ message: "invalid" }, { status: 401 });
      }
      return new Response(null, { status: fail ? 500 : 201 });
    },
  });
  const send = (body, headers = {}) => {
    const h = new Headers({ origin: ORIGIN, "content-type": "application/json", "x-forwarded-for": "192.0.2.1, 10.0.0.1" });
    for (const [k, v] of Object.entries(headers)) {
      if (v === null) h.delete(k);
      else h.set(k, v);
    }
    return handler(new Request(ORIGIN + "/api/feedback", {
      method: "POST",
      headers: h,
      body: typeof body === "string" ? body : JSON.stringify(body),
    }));
  };
  return { calls, send, advance: (ms) => { time += ms; } };
}

test("feedback accepts rating only, text only, or both", () => {
  assert.deepEqual(validateFeedback({ rating: 1 }).value, { rating: 1, message: null, contact_email: null, page: null });
  assert.equal(validateFeedback({ message: "  Helpful  " }).value.message, "Helpful");
  const both = validateFeedback({ rating: 5, message: "x".repeat(2000), contact_email: " person@example.com ", page: "schemes" });
  assert.equal(both.value.contact_email, "person@example.com");
  assert.equal(both.value.page, "schemes");
});

test("feedback rejects empty and invalid submissions", () => {
  for (const bad of [
    null, [], "text", {}, { rating: null, message: "  \n " },
    { contact_email: "person@example.com" },
    { rating: 0 }, { rating: 6 }, { rating: 2.5 }, { rating: "5" }, { rating: true },
    { message: 12 }, { message: "x".repeat(2001) }, { message: "a\u0000b" },
    { rating: 3, contact_email: "not-an-email" },
    { rating: 3, contact_email: 42 },
    { rating: 3, contact_email: "a".repeat(250) + "@example.com" },
    { rating: 3, page: "unknown" },
  ]) assert.ok(validateFeedback(bad).error, JSON.stringify(bad));
});

test("guest feedback is inserted without returning rows and ignores supplied ids", async () => {
  const t = setup();
  const res = await t.send(
    { rating: 4, user_id: USER, id: "custom", page: "ask" },
    { "user-agent": "U".repeat(500) },
  );
  assert.equal(res.status, 201);
  assert.deepEqual(await res.json(), { ok: true });
  assert.equal(t.calls.length, 1);
  const { url, options } = t.calls[0];
  assert.equal(url, "https://example.supabase.co/rest/v1/feedback");
  assert.equal(options.headers.Prefer, "return=minimal");
  const row = JSON.parse(options.body);
  assert.equal(row.user_id, null);
  assert.equal(row.id, undefined);
  assert.equal(row.user_agent.length, 300);
  assert.equal(row.app_version, "abc123");
});

test("signed-in feedback uses the verified user and rejects invalid tokens", async () => {
  const t = setup();
  const ok = await t.send(
    { message: "Good", user_id: "someone-else", contact_email: "other@example.com" },
    { "x-supabase-authorization": "Bearer " + TOKEN },
  );
  assert.equal(ok.status, 201);
  const insert = t.calls.at(-1);
  assert.equal(insert.options.headers.Authorization, "Bearer " + TOKEN);
  assert.equal(JSON.parse(insert.options.body).user_id, USER);
  assert.equal(JSON.parse(insert.options.body).contact_email, null);

  for (const value of ["Bearer bad.bad.bad", "malformed"]) {
    const res = await t.send({ rating: 3 }, { "x-supabase-authorization": value });
    assert.equal(res.status, 401);
  }
  assert.equal(t.calls.filter((c) => c.url.endsWith("/rest/v1/feedback")).length, 1);
});

test("feedback rejects foreign origins and malformed or oversized bodies", async () => {
  const t = setup();
  assert.equal((await t.send({ rating: 5 }, { origin: null })).status, 403);
  assert.equal((await t.send({ rating: 5 }, { origin: "https://evil.example" })).status, 403);
  assert.equal((await t.send({ rating: 5 }, { "content-type": "text/plain" })).status, 400);
  assert.equal((await t.send("{")).status, 400);
  assert.equal((await t.send({ message: "x".repeat(17000) })).status, 413);
  assert.equal((await t.send({})).status, 400);
  assert.equal(t.calls.length, 0);
});

test("feedback allows five requests per IP per ten minutes", async () => {
  const t = setup();
  for (let i = 0; i < 5; i++) assert.equal((await t.send({ rating: 5 })).status, 201);
  const blocked = await t.send({ rating: 5 });
  assert.equal(blocked.status, 429);
  assert.ok(Number(blocked.headers.get("retry-after")) > 0);
  assert.equal((await t.send({ rating: 5 }, { "x-forwarded-for": "192.0.2.2" })).status, 201);
  t.advance(FEEDBACK_WINDOW + 1);
  assert.equal((await t.send({ rating: 5 })).status, 201);
});

test("storage failure returns a retryable error", async () => {
  const t = setup({ fail: true });
  const res = await t.send({ message: "Hello" });
  assert.equal(res.status, 502);
  assert.match((await res.json()).error, /try again/i);
});

const submitForm = (view) =>
  act(async () => {
    view.container.querySelector("form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true }));
  });

test("guest dialog requires a rating or comment and shows thanks", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return Response.json({ ok: true }, { status: 201 });
  };
  try {
    const view = render(createElement(FeedbackDialog, { page: "ask", returnFocus: null, onClose() {} }));
    const submit = [...view.container.querySelectorAll("button")].find((b) => b.type === "submit");
    assert.equal(submit.disabled, true);
    assert.ok(view.getByLabelText(/Email, if you'd like a reply/));
    assert.equal(view.getByLabelText(/Your comments/).maxLength, 2000);
    await act(async () => view.getByLabelText("4 stars – Good").click());
    assert.equal(submit.disabled, false);
    await submitForm(view);
    assert.equal(calls.length, 1);
    assert.equal(JSON.parse(calls[0].options.body).rating, 4);
    assert.ok(view.getByText("Thank you!"));
  } finally {
    globalThis.fetch = original;
  }
});

test("signed-in dialog links the session and keeps input after an error", async () => {
  const original = globalThis.fetch;
  const calls = [];
  let ok = false;
  globalThis.fetch = async (url, options) => {
    calls.push(options);
    return ok ? Response.json({ ok: true }, { status: 201 }) : Response.json({ error: "Try again later." }, { status: 502 });
  };
  try {
    const view = render(createElement(FeedbackDialog, {
      signedIn: true,
      userEmail: "person@example.com",
      getAccessToken: async () => TOKEN,
      page: "schemes",
      returnFocus: null,
      onClose() {},
    }));
    assert.equal(view.container.querySelector('input[type="email"]'), null);
    await act(async () => view.getByLabelText("5 stars – Excellent").click());
    await submitForm(view);
    assert.match(view.getByRole("alert").textContent, /Try again later/);
    assert.equal(view.getByLabelText("5 stars – Excellent").checked, true);
    assert.equal(calls[0].headers["X-Supabase-Authorization"], "Bearer " + TOKEN);
    ok = true;
    await submitForm(view);
    assert.ok(view.getByText("Thank you!"));
  } finally {
    globalThis.fetch = original;
  }
});

test("account menu opens feedback", async () => {
  let opened = 0;
  const view = render(createElement(AccountControls, {
    user: { email: "person@example.com" },
    onFeedback() { opened++; },
  }));
  await act(async () => view.getByLabelText("Account menu").click());
  await act(async () => view.getByText("Send feedback").click());
  assert.equal(opened, 1);
});

test("shared database rate limit is returned as HTTP 429", async () => {
  let sentHeaders;
  const handler = createFeedbackHandler({
    env: { SUPABASE_URL: "https://example.supabase.co", SUPABASE_PUBLISHABLE_KEY: "sb_publishable_test" },
    fetchImpl: async (_url, options) => {
      sentHeaders = options.headers;
      return Response.json({ code: "PT429", message: "feedback_rate_limited" }, { status: 429 });
    },
  });
  const res = await handler(new Request(ORIGIN + "/api/feedback", {
    method: "POST",
    headers: { origin: ORIGIN, "content-type": "application/json", "x-forwarded-for": "192.0.2.10" },
    body: JSON.stringify({ rating: 5 }),
  }));
  assert.equal(res.status, 429);
  assert.ok(res.headers.get("retry-after"));
  assert.match(sentHeaders["X-Nyaya-Feedback-Client"], /^[0-9a-f]{64}$/);
});
