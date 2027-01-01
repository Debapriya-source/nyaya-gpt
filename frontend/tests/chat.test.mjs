import test from "node:test";
import assert from "node:assert/strict";
import { appendTurn, greeting } from "../src/lib/chat.mjs";
test("greetings become a titled matter without losing notes or manual titles", () => {
  assert.ok(greeting("Hi!"));
  assert.ok(!greeting("Hi, my phone was stolen"));
  const start = appendTurn(null, { key: "hello", question: "Hi" }, "1");
  const turn = { key: "theft", question: "Hi, my phone was stolen" };
  const next = appendTurn({ ...start, notes: "notes" }, turn, "1");
  assert.equal(next.title, "my phone was stolen");
  assert.equal(next.notes, "notes");
  assert.equal(next.turns.length, 2);
  assert.equal(
    appendTurn({ ...start, renamed: true, title: "My case" }, turn, "1").title,
    "My case",
  );
});
