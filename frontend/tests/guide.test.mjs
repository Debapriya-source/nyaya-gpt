import test from "node:test";
import assert from "node:assert/strict";
import { classify, prepare, topics } from "../src/lib/guide.mjs";
import { check, catalogue } from "../src/lib/schemes.mjs";
test("safety takes priority", () => {
  for (const q of ["unsafe phone stolen", "under attack", "threat of violence"])
    assert.equal(classify(q), "danger");
});
test("supported and unsupported prompts", () => {
  for (const [q, k] of [
    ["Someone took my phone", "theft"],
    ["Article 14", "equality"],
    ["Article 19", "speech"],
    ["Article 21", "liberty"],
    ["article 210", "hold"],
    ["UPI scam", "fraud"],
    ["rental deposit", "other"],
    ["show schemes", "schemes"],
  ])
    assert.equal(classify(q), k);
});
test("citations point to official sites", () => {
  for (const url of [
    ...Object.values(topics)
      .map((t) => t[3])
      .filter(Boolean),
    ...catalogue.map((d) => d[7]),
  ])
    assert.match(new URL(url).hostname, /\.gov\.in$|\.nic\.in$/);
});
test("independent checklists", () => {
  const a = prepare("a", "theft"),
    b = prepare("b", "theft");
  a.checks[0] = true;
  assert.equal(b.checks[0], false);
});
const profile = {
  age: 32,
  gender: "Woman",
  account: "Yes",
  lpg: "No",
  poor: "Unsure",
  tax: "No",
};
test("age boundaries and excluded profiles", () => {
  for (const age of [17, 121, 18.3])
    assert.equal(check(0, { ...profile, age }), null);
  for (const [i, max] of [
    [0, 50],
    [1, 70],
    [2, 40],
  ]) {
    assert.match(check(i, { ...profile, age: max }), /cut-off/);
    assert.equal(check(i, { ...profile, age: max + 1 }), null);
  }
  assert.equal(check(4, profile), null);
  assert.ok(check(4, { age: 70 }));
  assert.equal(check(2, { ...profile, tax: "Yes" }), null);
  assert.match(check(3, profile), /Check household/);
  assert.equal(check(3, { ...profile, lpg: "Yes" }), null);
});
