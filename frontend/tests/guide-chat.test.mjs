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

function controlledStream() {
  const encoder = new TextEncoder();
  let controller;
  const stream = new ReadableStream({
    start(c) {
      controller = c;
    },
  });
  return {
    response: new Response(stream, { status: 200, headers: { "content-type": "application/x-ndjson" } }),
    async send(...events) {
      await act(async () => {
        controller.enqueue(encoder.encode(events.map((e) => JSON.stringify(e) + "\n").join("")));
        await new Promise((r) => setTimeout(r, 20));
      });
    },
    async close() {
      await act(async () => {
        controller.close();
        await new Promise((r) => setTimeout(r, 20));
      });
    },
  };
}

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

test("streams an answer into one bot bubble with thinking and citations", async () => {
  const original = globalThis.fetch;
  let releaseFirst;
  const first = new Promise((resolve) => {
    releaseFirst = resolve;
  });
  let releaseRest;
  const rest = new Promise((resolve) => {
    releaseRest = resolve;
  });
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), auth: init.headers.Authorization });
    const stream = ndjsonStream(
      [
        { type: "meta", citations: [], showReasoning: true },
        { type: "reasoning", text: "Check the theft provision." },
        { type: "token", text: "Report the theft " },
        { type: "token", text: "to the police." },
        {
          type: "done",
          answer: "Report the theft to the police.",
          citations: [
            {
              id: "BNS:303",
              act: "BNS",
              number: "303",
              title: "Theft",
              url: "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNS.html#303",
              label: "BNS s.303",
              excerpt: "303. (1) Whoever, intending to take dishonestly",
            },
          ],
          reasoningMs: 1200,
        },
      ],
      async (event) => {
        if (event.type === "reasoning") await first;
        if (event.type === "token" && event.text.startsWith("to the")) await rest;
      },
    );
    return new Response(stream, { status: 200, headers: { "content-type": "application/x-ndjson" } });
  };
  const view = mount();
  try {
    await ask(view, "Someone stole my phone on the bus. What can I do?");
    await act(async () => {
      await new Promise((r) => setTimeout(r, 20));
    });
    assert.equal(calls.length, 1);
    assert.match(calls[0].url, /\/api\/answer$/);
    assert.equal(calls[0].auth, undefined);
    assert.equal(view.container.querySelectorAll(".user").length, 1);
    assert.ok(view.getByLabelText("NyayaGPT is typing"));

    releaseFirst();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    const livePanel = view.container.querySelector("details.thinking");
    assert.ok(livePanel);
    assert.equal(livePanel.open, true);
    assert.equal(livePanel.querySelector("summary").textContent, "Thinking…");
    assert.equal(view.queryByLabelText("NyayaGPT is typing"), null);
    assert.doesNotMatch(view.container.textContent, /Report the theft/);

    await act(async () => {
      await new Promise((r) => setTimeout(r, 750));
    });
    // The answer has started, so the reasoning panel is collapsed but still present.
    assert.match(view.container.textContent, /Thought for/);
    const panel = view.container.querySelector("details.thinking");
    assert.ok(panel);
    assert.equal(panel.open, false);
    assert.equal(view.getByLabelText("Your question").value, "");
    assert.equal(view.getByLabelText("Ask Nyaya").disabled, true);
    assert.match(view.container.textContent, /Check the theft provision/);
    assert.match(view.container.textContent, /Report the theft/);
    assert.doesNotMatch(view.container.textContent, /to the police/);

    releaseRest();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 40));
    });
    const bubbles = view.container.querySelectorAll(".bot");
    assert.equal(bubbles.length, 1);
    assert.equal(view.container.querySelectorAll(".user").length, 1);
    assert.match(bubbles[0].textContent, /Report the theft to the police/);
    assert.equal((view.container.textContent.match(/Report the theft to the police/g) || []).length, 1);
    const cited = bubbles[0].querySelector("details.citations");
    assert.ok(cited);
    assert.equal(cited.open, false);
    const section = cited.querySelector("details");
    assert.equal(section.open, false);
    await act(async () => {
      cited.open = true;
      section.open = true;
    });
    assert.match(section.textContent, /Whoever, intending to take dishonestly/);
    assert.match(bubbles[0].textContent, /AI-generated/);
    const donePanel = bubbles[0].querySelector("details.thinking");
    assert.equal(donePanel.open, false);
    await act(async () => {
      donePanel.open = true;
      donePanel.dispatchEvent(new dom.window.Event("toggle"));
    });
    assert.equal(bubbles[0].querySelector("details.thinking").open, true);
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
});

test("How do I file an FIR? goes to /api/answer instead of the local hold", async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url) => {
    calls.push(String(url));
    const stream = ndjsonStream([
      { type: "meta", citations: [], showReasoning: true },
      { type: "token", text: "Give the information to the police (BNSS s.173)." },
      {
        type: "done",
        answer: "Give the information to the police (BNSS s.173).",
        citations: [
          {
            id: "BNSS:173",
            act: "BNSS",
            number: "173",
            title: "Information in cognizable cases",
            url: "https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNSS.html#173",
            label: "BNSS s.173",
            excerpt: "173. (1) Every information relating to the commission of a cognizable offence",
          },
        ],
      },
    ]);
    return new Response(stream, { status: 200 });
  };
  const view = mount();
  try {
    await ask(view, "How do I file an FIR?");
    await act(async () => {
      await new Promise((r) => setTimeout(r, 40));
    });
    assert.equal(calls.length, 1);
    assert.match(calls[0], /\/api\/answer$/);
    assert.match(view.container.textContent, /BNSS s\.173/);
    assert.doesNotMatch(view.container.textContent, /enough verified material/);
    assert.equal(view.container.querySelectorAll(".bot").length, 1);
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
});

test("shows the disclaimer once and clears the composer on send", async () => {
  const original = globalThis.fetch;
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  globalThis.fetch = async () => {
    const stream = ndjsonStream(
      [
        { type: "meta", citations: [], showReasoning: true },
        { type: "token", text: "Theft is covered by BNS s.303." },
        {
          type: "done",
          answer: "Theft is covered by BNS s.303.\n\nGeneral information only, not legal advice.",
          citations: [],
        },
      ],
      async (event) => {
        if (event.type === "done") await gate;
      },
    );
    return new Response(stream, { status: 200 });
  };
  const view = mount();
  try {
    await ask(view, "What is the punishment for theft?");
    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    assert.equal(view.getByLabelText("Your question").value, "");
    release();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 80));
    });
    const bubble = view.container.querySelector(".bot");
    assert.match(bubble.textContent, /Theft is covered by BNS s\.303/);
    assert.equal((bubble.textContent.match(/General information only, not legal advice/g) || []).length, 1);
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
});

test("opens the thinking panel on reasoning, streams more reasoning and collapses when the answer starts", async () => {
  const original = globalThis.fetch;
  const s = controlledStream();
  globalThis.fetch = async () => s.response;
  const view = mount();
  try {
    await ask(view, "What is the punishment for theft?");
    await s.send({ type: "meta", citations: [], showReasoning: true });
    assert.ok(view.getByLabelText("NyayaGPT is typing"));

    await s.send({ type: "reasoning", text: "Look at BNS s.303." });
    let panel = view.container.querySelector("details.thinking");
    assert.ok(panel);
    assert.equal(panel.open, true);
    assert.equal(panel.querySelector("summary").textContent, "Thinking…");
    assert.equal(panel.querySelector("p").textContent, "Look at BNS s.303.");
    assert.equal(view.queryByLabelText("NyayaGPT is typing"), null);

    await s.send({ type: "reasoning", text: " Then check the punishment." });
    panel = view.container.querySelector("details.thinking");
    assert.equal(panel.open, true);
    assert.equal(panel.querySelector("p").textContent, "Look at BNS s.303. Then check the punishment.");

    // After a longer reasoning phase, the first token collapses the panel immediately.
    await pause(750);
    assert.equal(view.container.querySelector("details.thinking").open, true);
    await s.send({ type: "token", text: "Theft is covered by BNS s.303." });
    panel = view.container.querySelector("details.thinking");
    assert.equal(panel.open, false);
    assert.match(panel.querySelector("summary").textContent, /Thought for/);
    assert.match(view.container.querySelector(".generated").textContent, /Theft is covered/);

    await s.send({ type: "done", answer: "Theft is covered by BNS s.303.", citations: [], reasoningMs: 800 });
    await s.close();
    await pause(50);
    assert.equal(view.container.querySelectorAll(".bot").length, 1);
    assert.equal(view.container.querySelector("details.thinking").open, false);
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
});

for (const reduced of [false, true]) {
  test("shows an open thinking panel before the answer when the whole reply arrives at once" + (reduced ? " (reduced motion)" : ""), async () => {
    const original = globalThis.fetch;
    const originalMedia = globalThis.matchMedia;
    if (reduced) globalThis.matchMedia = () => ({ matches: true });
    globalThis.fetch = async () =>
      new Response(
        [
          { type: "meta", citations: [], showReasoning: true },
          { type: "reasoning", text: "Check the theft provision." },
          { type: "token", text: "Theft is covered by BNS s.303." },
          { type: "done", answer: "Theft is covered by BNS s.303.", citations: [], reasoningMs: 30 },
        ]
          .map((e) => JSON.stringify(e) + "\n")
          .join(""),
        { status: 200 },
      );
    const view = mount();
    try {
      await ask(view, "What is the punishment for theft?");
      await pause(300);
      const panel = view.container.querySelector("details.thinking");
      assert.ok(panel);
      assert.equal(panel.open, true);
      assert.equal(panel.querySelector("summary").textContent, "Thinking…");
      assert.match(panel.textContent, /Check the theft provision/);
      assert.doesNotMatch(view.container.textContent, /Theft is covered by BNS s.303/);
      assert.equal(view.queryByLabelText("NyayaGPT is typing"), null);

      await pause(600);
      assert.equal(view.container.querySelectorAll(".bot").length, 1);
      const done = view.container.querySelector("details.thinking");
      assert.equal(done.open, false);
      assert.match(done.querySelector("summary").textContent, /Thought for 1s/);
      assert.equal((view.container.textContent.match(/Theft is covered by BNS s\.303\./g) || []).length, 1);
    } finally {
      cleanup();
      globalThis.fetch = original;
      if (originalMedia === undefined) delete globalThis.matchMedia;
      else globalThis.matchMedia = originalMedia;
    }
  });
}

test("holds the thinking panel when the answer arrives only in the done event", async () => {
  const original = globalThis.fetch;
  const s = controlledStream();
  globalThis.fetch = async () => s.response;
  const view = mount();
  try {
    await ask(view, "What is the punishment for theft?");
    await s.send(
      { type: "reasoning", text: "Check the theft provision." },
      { type: "done", answer: "Theft is covered by BNS s.303.", citations: [] },
    );
    await s.close();
    assert.equal(view.container.querySelector("details.thinking").open, true);
    assert.doesNotMatch(view.container.textContent, /Theft is covered by BNS s.303/);
    await pause(850);
    assert.equal(view.container.querySelector("details.thinking").open, false);
    assert.match(view.container.textContent, /Theft is covered by BNS s.303/);
    assert.equal(view.container.querySelectorAll(".bot").length, 1);
  } finally {
    cleanup();
    globalThis.fetch = original;
  }
});

test("expanding a thinking panel scrolls to the bottom only if the reader was there", async () => {
  const original = globalThis.fetch;
  const originalMedia = globalThis.matchMedia;
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.fetch = async () =>
    new Response(
      [
        { type: "reasoning", text: "Check the theft provision." },
        { type: "token", text: "Theft is covered by BNS s.303." },
        { type: "done", answer: "Theft is covered by BNS s.303.", citations: [] },
      ]
        .map((e) => JSON.stringify(e) + "\n")
        .join(""),
      { status: 200 },
    );
  const view = mount();
  try {
    await ask(view, "What is the punishment for theft?");
    await pause(850);
    const box = view.container.querySelector(".chatScroll");
    const panel = view.container.querySelector("details.thinking");
    assert.ok(box && panel);
    let top = 400;
    Object.defineProperties(box, {
      clientHeight: { configurable: true, get: () => 200 },
      scrollHeight: { configurable: true, get: () => (panel.open ? 900 : 600) },
      scrollTop: {
        configurable: true,
        get: () => top,
        set: (v) => {
          top = Math.min(v, box.scrollHeight - box.clientHeight);
        },
      },
    });

    async function toggle(scrollSideEffect = false) {
      await act(async () => {
        panel.querySelector("summary").click();
        if (scrollSideEffect) box.dispatchEvent(new dom.window.Event("scroll"));
        await new Promise((r) => setTimeout(r, 20));
      });
    }

    assert.equal(panel.open, false);
    await toggle(true);
    assert.equal(panel.open, true);
    assert.equal(top, 700);

    await toggle();
    assert.equal(panel.open, false);

    // The reader has scrolled up to an earlier message.
    top = 50;
    await act(async () => {
      box.dispatchEvent(new dom.window.Event("scroll"));
    });
    await toggle();
    assert.equal(panel.open, true);
    assert.equal(top, 50);
  } finally {
    cleanup();
    globalThis.fetch = original;
    if (originalMedia === undefined) delete globalThis.matchMedia;
    else globalThis.matchMedia = originalMedia;
  }
});
