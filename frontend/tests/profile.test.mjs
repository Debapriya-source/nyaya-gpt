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

const { createElement, useState } = await import("react");
const { render, cleanup, act } = await import("@testing-library/react");
const P = await import("../src/components/Profile.jsx");

const click = (el) => act(async () => el.click());
const type = (el, value) =>
  act(async () => {
    const proto = el.tagName === "SELECT" ? dom.window.HTMLSelectElement.prototype : dom.window.HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(el, value);
    el.dispatchEvent(new dom.window.Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true }));
  });

test.afterEach(() => cleanup());

test("welcome dialog offers sign up, sign in and guest", async () => {
  const hits = [];
  const view = render(
    createElement(P.Welcome, {
      onSignUp: () => hits.push("signup"),
      onSignIn: () => hits.push("signin"),
      onGuest: () => hits.push("guest"),
    }),
  );
  const buttons = [...view.container.querySelectorAll("button")].map((b) => b.textContent);
  assert.ok(buttons.includes("Sign up") && buttons.includes("Sign in") && buttons.includes("Continue as guest"));
  await click(view.getByText("Sign up"));
  await click(view.getByText("Continue as guest"));
  assert.deepEqual(hits, ["signup", "guest"]);
});

test("sign-up form validates and shows check-your-email after sign-up", async () => {
  const calls = [];
  const api = {
    auth: {
      signUp: async (args) => {
        calls.push(args);
        return { data: { user: { identities: [{ id: "i" }] }, session: null }, error: null };
      },
    },
  };
  function Host() {
    const [mode, setMode] = useState("signup");
    return createElement(P.AuthDialog, { api, mode, setMode, google: true, onClose() {} });
  }
  const view = render(createElement(Host));
  assert.ok(view.getByText("Create your account"));
  assert.ok(view.getByText("Continue with Google"));
  await type(view.container.querySelector("input[name=name]"), "Asha Rao");
  await type(view.container.querySelector("input[name=email]"), "asha@example.invalid");
  await type(view.container.querySelector("input[name=password]"), "short");
  assert.match(view.container.querySelector("#passwordHint").textContent, /Too short/);
  await type(view.container.querySelector("input[name=password]"), "Correct-Horse-9");
  assert.match(view.container.querySelector("#passwordHint").textContent, /Strong/);
  await act(async () => {
    view.container.querySelector("form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true }));
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].email, "asha@example.invalid");
  assert.equal(calls[0].options.data.full_name, "Asha Rao");
  assert.ok(view.getByText("Check your email"));
  assert.match(view.container.textContent, /confirmation link/);
});

test("sign-in shows a clear error for wrong credentials and links to reset", async () => {
  const api = {
    auth: {
      signInWithPassword: async () => ({ data: null, error: { code: "invalid_credentials", message: "Invalid login credentials" } }),
    },
  };
  function Host() {
    const [mode, setMode] = useState("signin");
    return createElement(P.AuthDialog, { api, mode, setMode, google: false, onClose() {} });
  }
  const view = render(createElement(Host));
  await type(view.container.querySelector("input[name=email]"), "asha@example.invalid");
  await type(view.container.querySelector("input[name=password]"), "wrong-password");
  await act(async () => {
    view.container.querySelector("form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true }));
  });
  assert.equal(view.container.querySelector("[role=alert]").textContent, "Email or password is incorrect.");
  await click(view.getByText("Forgot password?"));
  assert.ok(view.getByText("Reset your password"));
});

test("signed-out header shows Sign in and Sign up buttons", async () => {
  const hits = [];
  const view = render(createElement(P.AccountControls, { user: null, onSignIn: () => hits.push("in"), onSignUp: () => hits.push("up") }));
  await click(view.getByText("Sign in"));
  await click(view.getByText("Sign up"));
  assert.deepEqual(hits, ["in", "up"]);
});

test("avatar menu shows initials, profile settings and logs out", async () => {
  const hits = [];
  const user = { email: "asha.rao@example.invalid", user_metadata: { full_name: "Asha Rao" } };
  const view = render(
    createElement(P.AccountControls, {
      user,
      profile: { display_name: "Asha Rao" },
      onSettings: () => hits.push("settings"),
      onLogout: () => hits.push("logout"),
    }),
  );
  const avatar = view.getByLabelText("Account menu");
  assert.equal(avatar.textContent, "AR");
  assert.equal(view.queryByRole("menu"), null);
  await click(avatar);
  const menu = view.getByRole("menu");
  assert.match(menu.textContent, /Asha Rao/);
  assert.match(menu.textContent, /asha\.rao@example\.invalid/);
  await click(view.getByRole("menuitem", { name: "Profile & settings" }));
  await click(avatar);
  await click(view.getByRole("menuitem", { name: "Log out" }));
  assert.deepEqual(hits, ["settings", "logout"]);
  assert.equal(P.initials("", "bob@example.com"), "BO");
});

test("onboarding marks every detail optional, explains the use, and Skip completes it", async () => {
  const saved = [];
  const user = { email: "g@example.invalid", user_metadata: { full_name: "Google User", avatar_url: "https://example.invalid/p.png" } };
  const view = render(
    createElement(P.Onboarding, { user, profile: { display_name: "Google User" }, onSave: async (p) => saved.push(p) }),
  );
  const tags = [...view.container.querySelectorAll(".optionalTag")].map((t) => t.textContent);
  assert.equal(tags.length, 4);
  assert.ok(tags.every((t) => t === "Optional"));
  assert.ok(view.container.textContent.includes(P.OPTIONAL_NOTE));
  assert.equal(view.container.querySelector("img").getAttribute("src"), "https://example.invalid/p.png");
  assert.ok(view.container.querySelectorAll("select[name=state] option").length >= 36);
  await click(view.getByText("Skip"));
  assert.equal(saved.length, 1);
  assert.ok(saved[0].onboarding_completed_at);
  assert.equal("gender" in saved[0], false);
});

test("onboarding Save stores the optional details and completes onboarding", async () => {
  const saved = [];
  const view = render(
    createElement(P.Onboarding, { user: { email: "e@example.invalid", user_metadata: {} }, profile: {}, onSave: async (p) => saved.push(p) }),
  );
  await type(view.container.querySelector("input[name=date_of_birth]"), "1990-05-01");
  await type(view.container.querySelector("select[name=gender]"), "woman");
  await type(view.container.querySelector("select[name=state]"), "Kerala");
  await click(view.getByText("Save"));
  assert.equal(saved[0].date_of_birth, "1990-05-01");
  assert.equal(saved[0].gender, "woman");
  assert.equal(saved[0].state, "Kerala");
  assert.ok(saved[0].onboarding_completed_at);
});

test("settings can edit and clear optional details and log out", async () => {
  const saved = [];
  let loggedOut = false;
  const view = render(
    createElement(P.Settings, {
      user: { email: "e@example.invalid", user_metadata: {} },
      profile: { display_name: "E", date_of_birth: "1980-01-01", gender: "man", state: "Delhi" },
      onSave: async (p) => saved.push(p),
      onLogout: () => (loggedOut = true),
      onClose() {},
    }),
  );
  assert.equal(view.container.querySelector("select[name=state]").value, "Delhi");
  await click(view.getByText("Clear optional details"));
  assert.deepEqual(saved[0], { date_of_birth: null, gender: null, state: null });
  await click(view.getByText("Log out"));
  assert.equal(loggedOut, true);
});

test("password hint is a block below the password input with a small gap", async () => {
  const { readFileSync } = await import("node:fs");
  const style = document.createElement("style");
  style.textContent = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  document.head.appendChild(style);
  try {
    const view = render(
      createElement(P.AuthDialog, { api: { auth: {} }, mode: "signup", setMode() {}, google: false, onClose() {} }),
    );
    const input = view.container.querySelector("input[name=password]");
    const hint = view.container.querySelector("#passwordHint");
    assert.equal(input.nextElementSibling, hint);
    assert.equal(input.getAttribute("aria-describedby"), hint.id);
    const computed = dom.window.getComputedStyle(hint);
    assert.equal(computed.display, "block");
    assert.ok(parseFloat(computed.marginTop) >= 4 && parseFloat(computed.marginTop) <= 8);
    assert.equal(parseFloat(computed.paddingTop || "0"), 0);
    assert.equal(parseFloat(computed.paddingBottom || "0"), 0);
  } finally {
    style.remove();
  }
});

test("Google sign-in and sign-up show a decorative multicolor logo and start Google OAuth", async () => {
  for (const mode of ["signup", "signin"]) {
    const calls = [];
    const api = {
      auth: {
        signInWithOAuth: async (args) => {
          calls.push(args);
          return { error: null };
        },
      },
    };
    const view = render(
      createElement(P.AuthDialog, { api, mode, setMode() {}, google: true, onClose() {} }),
    );
    const button = view.getByRole("button", { name: "Continue with Google" });
    assert.equal(button.getAttribute("type"), "button");
    const svg = button.querySelector("svg");
    assert.ok(svg);
    assert.equal(button.firstElementChild, svg);
    assert.equal(svg.getAttribute("aria-hidden"), "true");
    assert.equal(svg.getAttribute("focusable"), "false");
    assert.equal(svg.getAttribute("width"), "18");
    assert.equal(svg.getAttribute("height"), "18");
    assert.deepEqual(
      [...svg.querySelectorAll("path")].map((path) => path.getAttribute("fill")),
      ["#4285F4", "#34A853", "#FBBC04", "#E94235"],
    );
    await click(button);
    assert.deepEqual(calls, [{ provider: "google", options: { redirectTo: "http://localhost/" } }]);
    view.rerender(createElement(P.AuthDialog, { api, mode: "forgot", setMode() {}, google: true, onClose() {} }));
    assert.equal(view.queryByRole("button", { name: "Continue with Google" }), null);
    view.rerender(createElement(P.AuthDialog, { api, mode, setMode() {}, google: false, onClose() {} }));
    assert.equal(view.queryByRole("button", { name: "Continue with Google" }), null);
    cleanup();
  }
});

test("avatar menu renders above clipped containers and closes on outside tap or Escape", async () => {
  const user = { id: "u1", email: "asha@example.invalid", user_metadata: {} };
  const hits = [];
  const view = render(
    createElement(
      "div",
      { style: { overflow: "hidden", height: 40 } },
      createElement(P.AccountControls, {
        user,
        profile: { display_name: "Asha Rao" },
        onSettings() {},
        onLogout() {},
        onFeedback() {},
        onDeleteAccount: () => hits.push("delete"),
      }),
    ),
  );
  const avatar = view.getByLabelText("Account menu");
  await click(avatar);
  const menu = view.getByRole("menu");
  assert.equal(menu.parentElement, document.body);
  assert.equal(view.container.contains(menu), false);
  for (const name of ["Profile & settings", "Send feedback", "Delete account", "Log out"])
    assert.ok(view.getByRole("menuitem", { name }));

  // A press inside the menu keeps it open.
  await act(async () => {
    menu.dispatchEvent(new dom.window.Event("touchstart", { bubbles: true }));
  });
  assert.ok(view.queryByRole("menu"));
  await act(async () => {
    document.body.dispatchEvent(new dom.window.Event("touchstart", { bubbles: true }));
  });
  assert.equal(view.queryByRole("menu"), null);

  await click(avatar);
  await act(async () => {
    document.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  });
  assert.equal(view.queryByRole("menu"), null);
  assert.equal(document.activeElement, avatar);

  await click(avatar);
  await click(view.getByRole("menuitem", { name: "Delete account" }));
  assert.deepEqual(hits, ["delete"]);
  assert.equal(view.queryByRole("menu"), null);
});
