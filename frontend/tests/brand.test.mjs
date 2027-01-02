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
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const { createElement } = await import("react");
const { render, cleanup, act } = await import("@testing-library/react");
const P = await import("../src/components/Profile.jsx");

import { readFileSync, existsSync } from "node:fs";
const { default: LogoMark, LogoFull, Wordmark } = await import("../src/components/Logo.jsx");
const { default: LogoLoader, BrandSplash } = await import("../src/components/LogoLoader.jsx");
const { default: Guide } = await import("../src/components/Guide.jsx");
const { LOGO_PATHS } = await import("../src/lib/logo.mjs");

const root = new URL("../", import.meta.url);
const read = (path) => readFileSync(new URL(path, root));

test("new brand renders in the app, welcome dialog and sign-up dialog", () => {
  const view = render(createElement("div", null,
    createElement(Guide, { initial: [], persist() {}, idle() {}, signedIn: false }),
    createElement(P.Welcome, { onSignUp() {}, onSignIn() {}, onGuest() {} }),
    createElement(P.AuthDialog, { api: null, mode: "signup", setMode() {}, onClose() {}, google: false }),
  ));
  const mast = view.container.querySelector(".mast");
  assert.ok(mast.querySelector('svg[data-brand="nyaya-n"]'));
  assert.equal(mast.textContent.trim(), "NyayaGPT");
  assert.equal(view.container.querySelectorAll(".orbit").length, 0);
  assert.equal(view.container.querySelectorAll(".authDialog img[src='/brand/logo-full.svg']").length, 2);
  const stops = [...mast.querySelectorAll("stop")].map((s) => s.getAttribute("stop-color"));
  for (const color of ["#FF9933", "#0B1F4D", "#138808"]) assert.ok(stops.includes(color));
  const ids = [...view.container.querySelectorAll("linearGradient")].map((g) => g.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const g of view.container.querySelectorAll('svg[data-brand="nyaya-n"] g')) {
    const ref = g.getAttribute("stroke").match(/url\(#(.+)\)/)[1];
    assert.ok(ids.includes(ref));
  }
});

test("brand assets include favicon, app icons and manifest", () => {
  for (const file of ["logo-mark.svg", "logo-full.svg", "favicon.svg"]) {
    const svg = read("public/brand/" + file).toString();
    assert.match(svg, /<svg[^>]+viewBox=/);
    assert.doesNotMatch(svg, /<image\b/);
  }
  assert.match(read("public/brand/logo-full.svg").toString(), /Know your rights/);
  for (const [file, size] of [
    ["favicon-32.png", 32], ["apple-touch-icon.png", 180],
    ["icon-192.png", 192], ["icon-512.png", 512],
  ]) {
    const png = read("public/brand/" + file);
    assert.equal(png.readUInt32BE(16), size);
    assert.equal(png.readUInt32BE(20), size);
  }
  const manifest = JSON.parse(read("public/manifest.webmanifest"));
  assert.equal(manifest.theme_color, "#0B1F4D");
  for (const icon of manifest.icons) assert.ok(existsSync(new URL("public" + icon.src, root)));
  assert.deepEqual(read("src/app/icon.svg"), read("public/brand/favicon.svg"));
});

test("logo loader draws the N before the scales, loops, and respects reduced motion", async () => {
  const saved = {
    raf: globalThis.requestAnimationFrame,
    caf: globalThis.cancelAnimationFrame,
    media: window.matchMedia,
    length: window.SVGElement.prototype.getTotalLength,
    point: window.SVGElement.prototype.getPointAtLength,
    now: performance.now,
  };
  let queue = new Map(), next = 1, now = 0, reduced = false;
  const listeners = new Set();
  globalThis.requestAnimationFrame = (cb) => { const id = next++; queue.set(id, cb); return id; };
  globalThis.cancelAnimationFrame = (id) => queue.delete(id);
  Object.defineProperty(performance, "now", { configurable: true, value: () => now });
  window.SVGElement.prototype.getTotalLength = function () { return 100; };
  window.SVGElement.prototype.getPointAtLength = function (d) { return { x: d, y: 50 }; };
  window.matchMedia = () => ({
    get matches() { return reduced; },
    addEventListener(_, cb) { listeners.add(cb); },
    removeEventListener(_, cb) { listeners.delete(cb); },
  });
  const frame = async (time) => {
    now = time;
    await act(async () => {
      const current = [...queue.values()];
      queue.clear();
      current.forEach((cb) => cb(now));
    });
  };
  try {
    const view = render(createElement(BrandSplash));
    const paths = () => [...view.container.querySelectorAll("[data-loader-path]")];
    const dot = view.container.querySelector(".logoLoaderDot");
    const word = view.container.querySelector(".brandSplashWord");
    assert.equal(view.getByRole("status").textContent.includes("Opening NyayaGPT"), true);
    assert.equal(paths().length, LOGO_PATHS.length);
    await frame(450);
    assert.equal(paths()[0].style.visibility, "visible");
    assert.equal(paths()[1].style.visibility, "hidden");
    assert.ok(Number(dot.getAttribute("cx")) > 0);
    await frame(1300);
    assert.equal(Number(paths()[0].getAttribute("stroke-dashoffset")), 0);
    assert.equal(paths()[1].style.visibility, "visible");
    assert.equal(Number(word.style.opacity), 0);
    await frame(2300);
    for (const path of paths()) assert.equal(Number(path.getAttribute("stroke-dashoffset")), 0);
    assert.equal(Number(word.style.opacity), 1);
    await frame(2800);
    assert.ok(Number(view.container.querySelector(".logoLoaderArt").style.opacity) < 1);
    await frame(2970);
    assert.equal(paths()[1].style.visibility, "hidden");

    reduced = true;
    await act(async () => { for (const cb of listeners) cb(); });
    assert.equal(view.container.querySelector("svg").getAttribute("data-reduced-motion"), "true");
    for (const path of paths()) {
      assert.equal(path.style.visibility, "visible");
      assert.equal(path.getAttribute("stroke-dashoffset"), "0");
    }
    assert.equal(dot.style.visibility, "hidden");

    const small = render(createElement(LogoLoader, { size: 28 }));
    assert.equal(small.container.querySelector("svg").getAttribute("height"), "28");
    const combined = render(createElement("div", null, createElement(LogoMark), createElement(LogoFull), createElement(Wordmark)));
    assert.ok(combined.container.querySelector("svg"));
    cleanup();
    assert.equal(queue.size, 0);
  } finally {
    globalThis.requestAnimationFrame = saved.raf;
    globalThis.cancelAnimationFrame = saved.caf;
    window.matchMedia = saved.media;
    window.SVGElement.prototype.getTotalLength = saved.length;
    window.SVGElement.prototype.getPointAtLength = saved.point;
    Object.defineProperty(performance, "now", { configurable: true, value: saved.now });
  }
});
