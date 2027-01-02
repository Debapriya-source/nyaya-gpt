import "./jsx-hooks.mjs";
import { register } from "node:module";
register("./jsx-hooks.mjs", import.meta.url);

import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><html><body></body></html>", { url: "http://localhost/" });
for (const key of ["window", "document", "navigator", "HTMLElement", "Node", "MutationObserver", "getComputedStyle"]) {
  if (dom.window[key] === undefined) continue;
  try { globalThis[key] = dom.window[key]; }
  catch { Object.defineProperty(globalThis, key, { value: dom.window[key], configurable: true }); }
}
globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
if (!globalThis.crypto) globalThis.crypto = dom.window.crypto;

const { createElement } = await import("react");
const { render, cleanup, act } = await import("@testing-library/react");
const { default: Guide } = await import("../src/components/Guide.jsx");

function ndjsonStream(events, gate) {
  const encoder = new TextEncoder();
  return new ReadableStream({
    async start(controller) {
      for (const event of events) {
        if (gate) await gate(event);
        controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
      }
      controller.close();
    },
  });
}

function mount() {
  return render(
    createElement(Guide, {
      cloud: true,
      answers: true,
      initial: [],
      persist() {},
      idle() {},
      signedIn: false,
    }),
  );
}

const pause = (ms) =>
  act(async () => {
    await new Promise((r) => setTimeout(r, ms));
  });

async function ask(view, text) {
  const input = view.getByLabelText("Your question");
  await act(async () => {
    const setter = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, "value").set;
    setter.call(input, text);
    input.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
  });
  await act(async () => {
    view.getByLabelText("Ask Nyaya").click();
  });
}

const question = "What is theft?";
async function scenario(answerResponse) {
  const original = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (String(url).includes("/api/answer")) return answerResponse();
    return Response.json({ fallback: true });
  };
  const view = mount();
  try {
    await ask(view, question);
    await pause(120);
    return {
      draft: view.getByLabelText("Your question").value,
      text: view.container.textContent,
      users: view.container.querySelectorAll(".user").length,
    };
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
}

test("successful answer leaves the composer empty, including after a server retry", async () => {
  const r = await scenario(() => new Response(ndjsonStream([
    { type: "token", text: "Old partial text" },
    { type: "reset" },
    { type: "token", text: "Theft is defined in BNS s.303." },
    { type: "done", answer: "Theft is defined in BNS s.303.", citations: [] },
  ])));
  assert.equal(r.draft, "");
  assert.match(r.text, /Theft is defined in BNS s.303/);
  assert.doesNotMatch(r.text, /Old partial text/);
});

test("an accepted message with local guidance is not duplicated into the composer", async () => {
  const r = await scenario(() => new Response(ndjsonStream([{ type: "fallback" }])));
  assert.equal(r.users, 1);
  assert.equal(r.draft, "");
  assert.match(r.text, /AI answer unavailable/);
});

test("a Safari network failure shows a connection message and restores the unsent question", async () => {
  const r = await scenario(() => { throw new TypeError("Load failed"); });
  assert.equal(r.draft, question);
  assert.match(r.text, /connection was interrupted/);
  assert.doesNotMatch(r.text, /AI answer unavailable/);
});

test("a stream interrupted midway reports a connection problem", async () => {
  const r = await scenario(() => {
    let n = 0;
    return new Response(new ReadableStream({
      pull(controller) {
        if (n++ === 0) controller.enqueue(new TextEncoder().encode(JSON.stringify({ type: "token", text: "Partial" }) + "\n"));
        else controller.error(new TypeError("network error"));
      },
    }));
  });
  assert.match(r.text, /connection was interrupted/);
  assert.equal(r.draft, "");
});

test("a stream ending without a final event reports an interrupted connection", async () => {
  const r = await scenario(() => new Response(ndjsonStream([{ type: "meta", citations: [] }])));
  assert.match(r.text, /connection was interrupted/);
});

test("rejected requests restore the question", async () => {
  const r = await scenario(() => new Response(ndjsonStream([{ type: "fallback" }]), { status: 503 }));
  assert.equal(r.draft, question);
  assert.match(r.text, /AI answer unavailable/);
});

test("timeouts and malformed responses are distinguished from network failures", async () => {
  const timeout = await scenario(() => { throw new DOMException("Timed out", "TimeoutError"); });
  assert.match(timeout.text, /took too long/);
  assert.doesNotMatch(timeout.text, /connection was interrupted/);
  const malformed = await scenario(() => new Response("not json\n"));
  assert.match(malformed.text, /AI answer unavailable/);
  assert.doesNotMatch(malformed.text, /connection was interrupted/);
});
