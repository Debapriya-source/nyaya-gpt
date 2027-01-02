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

import { appendTurn } from "../src/lib/chat.mjs";
import { applyAutomaticTitle, needsAutomaticTitle, validateTitle } from "../src/lib/titles.mjs";
import { schemeChatRecord } from "../src/lib/scheme-chat.mjs";

const question = "I got a missing product in my parcel and amazon denied for any help saying that from there side the package was sent tamperproof. What should I do";
function matter() {
  const r = appendTurn(null, { key: "other", question, generated: { answer: "You can contact the consumer commission.", citations: [] } }, "matter-1");
  delete r.title_source;
  delete r.title_generated;
  return r;
}
function deferred() {
  let resolve;
  const promise = new Promise((r) => { resolve = r; });
  return { promise, resolve };
}
function setup(initial, titleResponse) {
  dom.window.scrollTo = () => {};
  globalThis.window.scrollTo = () => {};
  const calls = [];
  const state = { saved: initial, calls };
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    if (String(url) === "/api/prepare") {
      const body = JSON.parse(init.body);
      calls.push(body);
      const title = await titleResponse(body, calls.length);
      return Response.json(body.titleOnly
        ? (title ? { fallback: false, titleOnly: true, title } : { fallback: true })
        : {
            fallback: false,
            steps: ["Save the order confirmation", "Photograph the delivered parcel", "Keep messages with the seller"],
            summary: ["An item is missing from a parcel.", "Open question: When was it delivered?"],
            ...(title ? { title } : {}),
          });
    }
    return new Response(ndjsonStream([
      { type: "done", answer: "The seller should deliver the goods you ordered.", citations: [] },
    ]));
  };
  state.view = render(createElement(Guide, {
    cloud: true, answers: true, initial,
    persist(records) { state.saved = records; },
    idle() {}, signedIn: false,
  }));
  state.close = () => { cleanup(); globalThis.fetch = original; };
  return state;
}

test("automatic titles preserve manual and scheme titles", () => {
  const r = matter();
  assert.equal(r.title, question.slice(0, 64));
  assert.equal(needsAutomaticTitle(r), true);
  const auto = applyAutomaticTitle(r, "Missing item from Amazon order", 1);
  assert.equal(auto.title_source, "auto");
  assert.equal(auto.title, "Missing item from Amazon order");
  const next = appendTurn(auto, { key: "other", question: "What evidence should I keep?" }, r.id);
  assert.equal(next.title, auto.title);
  const manual = { ...r, title: "My parcel case", renamed: true, title_source: "user" };
  assert.equal(applyAutomaticTitle(manual, "Missing item from Amazon order", 1), manual);
  const legacyManual = { ...r, title: "My own custom title" };
  assert.equal(needsAutomaticTitle(legacyManual), false);
  const legacyFlag = { ...r, renamed: true };
  assert.equal(needsAutomaticTitle(legacyFlag), false);
  const scheme = schemeChatRecord({ id: "bharsha", name: "BHARSHA" }, {}, "scheme-1");
  const schemeTurn = appendTurn(scheme, { key: "schemes", question: "Am I eligible?" }, scheme.id);
  assert.equal(schemeTurn.title, "BHARSHA");
  assert.equal(needsAutomaticTitle(schemeTurn), false);
  assert.equal(validateTitle("Too short"), null);
  assert.equal(validateTitle("Contact person@example.com about order"), null);
});

test("first answer generates a title, and a failed title is retried on the next turn", async () => {
  const s = setup([], (_, n) => n === 1 ? null : "Missing item from Amazon order");
  try {
    await ask(s.view, question);
    await pause(180);
    assert.equal(s.calls[0].includeTitle, true);
    assert.equal(s.saved[0].title, question.slice(0, 64));
    assert.equal(s.saved[0].title_generated, false);

    await ask(s.view, "What evidence should I keep?");
    await pause(180);
    assert.equal(s.calls[1].includeTitle, true);
    assert.equal(s.saved[0].title, "Missing item from Amazon order");
    assert.equal(s.saved[0].title_source, "auto");

    await ask(s.view, "Can I ask for a replacement?");
    await pause(180);
    assert.equal(s.calls[2].includeTitle, undefined);
    assert.equal(s.saved[0].title, "Missing item from Amazon order");
  } finally { s.close(); }
});

test("loading matters backfills only legacy automatic titles without changing checklists", async () => {
  const old = matter();
  const manual = { ...matter(), id: "manual", title: "Startup name stolen", renamed: true };
  const scheme = {
    ...schemeChatRecord({ id: "bharsha", name: "BHARSHA" }, {}, "scheme"),
    turns: [{ key: "schemes", question: "Am I eligible?" }],
  };
  const s = setup([old, manual, scheme], () => "Missing item from Amazon order");
  try {
    await pause(150);
    assert.equal(s.calls.length, 1);
    assert.equal(s.calls[0].titleOnly, true);
    const saved = Object.fromEntries(s.saved.map((r) => [r.id, r]));
    assert.equal(saved[old.id].title, "Missing item from Amazon order");
    assert.equal(saved[old.id].title_source, "auto");
    assert.deepEqual(saved[old.id].steps, old.steps);
    assert.deepEqual(saved[old.id].checks, old.checks);
    assert.equal(saved.manual.title, "Startup name stolen");
    assert.equal(saved.scheme.title, "BHARSHA");
  } finally { s.close(); }
});

test("a delayed generated title cannot overwrite a manual rename", async () => {
  const gate = deferred();
  const old = matter();
  const s = setup([old], () => gate.promise);
  try {
    dom.window.HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
    dom.window.HTMLDialogElement.prototype.close = function () {
      this.removeAttribute("open");
      this.dispatchEvent(new dom.window.Event("close"));
    };
    await pause(30);
    assert.equal(s.calls.length, 1);
    let button = [...s.view.container.querySelectorAll("button")].find((b) => b.textContent.trim() === "Rename");
    if (!button) {
      const candidates = [...s.view.container.querySelectorAll("button")]
        .filter((b) => b.textContent.includes("I got a missing product"));
      if (candidates[0]) await act(async () => candidates[0].click());
      button = [...s.view.container.querySelectorAll("button")].find((b) => b.textContent.trim() === "Rename");
    }
    assert.ok(button, s.view.container.textContent);
    await act(async () => button.click());
    const input = [...document.querySelectorAll("input, textarea")].find((el) => el.value === old.title);
    assert.ok(input, document.body.innerHTML);
    await act(async () => {
      const proto = input.tagName === "TEXTAREA" ? dom.window.HTMLTextAreaElement.prototype : dom.window.HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, "value").set.call(input, "Chosen by user");
      input.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
    });
    const form = input.closest("form");
    await act(async () => {
      form.dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true }));
      form.closest("dialog")?.dispatchEvent(new dom.window.Event("close"));
    });
    await act(async () => { gate.resolve("Missing item from Amazon order"); });
    await pause(80);
    assert.equal(s.saved[0].title, "Chosen by user");
    assert.equal(s.saved[0].title_source, "user");
  } finally {
    gate.resolve(null);
    s.close();
  }
});
