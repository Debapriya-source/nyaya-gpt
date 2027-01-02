import "./jsx-hooks.mjs";
import { register } from "node:module";
register("./jsx-hooks.mjs", import.meta.url);

import test from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><html><body></body></html>", { url: "http://localhost/" });
for (const key of ["window", "document", "navigator", "HTMLElement", "Node", "MutationObserver", "getComputedStyle", "localStorage", "sessionStorage"]) {
  if (dom.window[key] === undefined) continue;
  try { globalThis[key] = dom.window[key]; }
  catch { Object.defineProperty(globalThis, key, { value: dom.window[key], configurable: true }); }
}
globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
if (!globalThis.crypto) globalThis.crypto = dom.window.crypto;
if (!dom.window.HTMLDialogElement.prototype.showModal)
  dom.window.HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };

const { createElement } = await import("react");
const { render, cleanup, act } = await import("@testing-library/react");
const { default: Guide } = await import("../src/components/Guide.jsx");
const P = await import("../src/components/Profile.jsx");

test.afterEach(() => cleanup());
const pause = (ms) => act(async () => { await new Promise((r) => setTimeout(r, ms)); });
const click = (el) => act(async () => el.click());

function schemesResponse() {
  return Response.json({
    total: 1, unfilteredTotal: 1, stateCount: 1, centralCount: 0, catalogTotal: 5185, hasMore: false, categories: [],
    schemes: [{
      id: "bharsha", name: "BHARSHA", level: "State", states: ["West Bengal"], categories: ["Education & Learning"],
      ministry: "Sports Department", desc: "Monthly assistance for unemployed youth.",
      url: "https://www.myscheme.gov.in/schemes/bharsha", age: [21, 45], reasons: [],
    }],
  });
}

test("Ask about this opens a new scheme chat with banner and suggested questions, and sends the scheme context", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u.startsWith("/api/schemes")) return schemesResponse();
    calls.push({ url: u, body: JSON.parse(init.body) });
    const events = [
      { type: "meta", citations: [] },
      { type: "token", text: "You may be eligible." },
      { type: "done", answer: "You may be eligible.", citations: [] },
    ];
    return new Response(events.map((e) => JSON.stringify(e) + "\n").join(""), { status: 200 });
  };
  const saved = [];
  try {
    const view = render(createElement(Guide, {
      cloud: true, answers: true, initial: [], idle() {}, signedIn: false,
      persist(records) { saved.push(records); },
    }));
    await click(view.getByRole("button", { name: "Schemes" }));
    const form = view.getByRole("form", { name: "Scheme eligibility form" });
    const age = form.querySelector("input[name=age]");
    await act(async () => {
      Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, "value").set.call(age, "30");
      age.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
    });
    const state = form.querySelector("select[name=state]");
    await act(async () => {
      Object.getOwnPropertyDescriptor(dom.window.HTMLSelectElement.prototype, "value").set.call(state, "West Bengal");
      state.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
    });
    await act(async () => { form.dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true })); });
    await pause(30);
    const askBtn = view.getByRole("button", { name: "Ask about BHARSHA" });
    assert.equal(askBtn.textContent, "Ask about this");
    await click(askBtn);
    await pause(30);
    assert.match(view.container.querySelector(".schemeContext").textContent, /Asking about:\s*BHARSHA/);
    assert.equal(view.container.querySelector(".chatbar strong").textContent, "BHARSHA");
    for (const q of ["Am I eligible?", "What documents do I need?", "How do I apply?"])
      assert.ok(view.getByRole("button", { name: q }));
    assert.ok(saved.at(-1).some((r) => r.scheme?.id === "bharsha" && r.title === "BHARSHA"));

    await click(view.getByRole("button", { name: "Am I eligible?" }));
    await pause(80);
    const chat = calls.find((c) => c.url === "/api/answer");
    assert.ok(chat, "chat request sent");
    assert.equal(chat.body.question, "Am I eligible?");
    assert.deepEqual(chat.body.scheme, { id: "bharsha", profile: { age: 30, state: "West Bengal" } });
    assert.match(view.container.textContent, /You may be eligible\./);
    assert.equal(view.container.querySelector(".chatbar strong").textContent, "BHARSHA");
    assert.equal(view.queryByRole("button", { name: "Schemes" }).getAttribute("aria-current"), null);
  } finally {
    globalThis.fetch = original;
  }
});

test("delete account dialog requires typing DELETE exactly and cancel is focused", async () => {
  let deleted = 0;
  let closed = 0;
  const view = render(createElement(P.DeleteAccountDialog, {
    email: "asha@example.invalid",
    onDelete: async () => { deleted++; },
    onClose: () => { closed++; },
  }));
  const text = view.container.textContent;
  assert.match(text, /profile/i);
  assert.match(text, /saved chats, matters/i);
  assert.match(text, /cannot be undone/);
  const confirm = [...view.container.querySelectorAll("button")].find((b) => b.textContent === "Delete my account");
  const cancel = [...view.container.querySelectorAll("button")].find((b) => b.textContent === "Cancel");
  assert.equal(confirm.disabled, true);
  assert.equal(document.activeElement, cancel);
  await click(cancel);
  assert.equal(closed, 1);
  const input = view.container.querySelector("input[name=confirm]");
  const setValue = async (v) => act(async () => {
    Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, "value").set.call(input, v);
    input.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
  });
  await setValue("delete");
  assert.equal(confirm.disabled, true);
  await setValue("DELETE ");
  assert.equal(confirm.disabled, true);
  await setValue("DELETE");
  assert.equal(confirm.disabled, false);
  await act(async () => { confirm.closest("form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true })); });
  await pause(10);
  assert.equal(deleted, 1);
  // While deletion runs the dialog stays locked; cancelling works before confirming.
  assert.equal(cancel.disabled, true);
});

test("delete account failure shows an error and keeps the dialog usable", async () => {
  const view = render(createElement(P.DeleteAccountDialog, {
    onDelete: async () => { throw new Error("nope"); },
    onClose() {},
  }));
  const input = view.container.querySelector("input[name=confirm]");
  await act(async () => {
    Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype, "value").set.call(input, "DELETE");
    input.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
  });
  const confirm = [...view.container.querySelectorAll("button")].find((b) => b.textContent === "Delete my account");
  await act(async () => { confirm.closest("form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true })); });
  await pause(10);
  assert.match(view.container.textContent, /Could not delete your account/);
  assert.equal(confirm.disabled, false);
});

test("account menu and settings offer Delete account", async () => {
  let opened = 0;
  const user = { id: "u1", email: "asha@example.invalid", user_metadata: {} };
  const view = render(createElement(P.AccountControls, {
    user, profile: null, onSettings() {}, onLogout() {}, onDeleteAccount: () => { opened++; },
  }));
  await click(view.getByLabelText("Account menu"));
  const item = view.getByRole("menuitem", { name: "Delete account" });
  await click(item);
  assert.equal(opened, 1);
  const settings = render(createElement(P.Settings, {
    user, profile: {}, onSave: async () => {}, onLogout() {}, onDeleteAccount: () => { opened++; }, onClose() {},
  }));
  await click(settings.getByRole("button", { name: "Delete account…" }));
  assert.equal(opened, 2);
});
