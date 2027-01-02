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
