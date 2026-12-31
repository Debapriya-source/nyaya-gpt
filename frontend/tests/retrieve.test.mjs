import { test } from "node:test";
import assert from "node:assert/strict";
import { retrieve, heading, sectionURL } from "../src/lib/retrieve.mjs";
test("every BNS section resolves directly to its own NCRB anchor", () => {
  for (let n = 1; n <= 358; n++) {
    const r = retrieve("BNS section " + n);
    assert.equal(r.exact, true);
    assert.deepEqual(r.ids, [String(n)]);
    assert.ok(heading(n));
    assert.equal(new URL(sectionURL(n)).hash, "#" + n);
  }
});
const cases = {
  "What is theft?": 303,
  "theft in a dwelling house": 305,
  "criminal trespass": 329,
  "criminal intimidation": 351,
  defamation: 356,
  "what is robbery": 309,
  kidnapping: 137,
  abduction: 138,
  "breach of trust": 316,
  forgery: 336,
  cheating: 318,
  extortion: 308,
  stalking: 78,
  "dowry death": 80,
  "wrongful confinement": 127,
  "wrongful restraint": 126,
  murder: 101,
  "trafficking of person": 143,
  snatching: 304,
  "organised crime": 111,
};
for (const [q, n] of Object.entries(cases))
  test("first source for " + q, () =>
    assert.equal(retrieve(q).ids?.[0], String(n)),
  );
for (const q of [
  "Can my employer fire me?",
  "can I get bail",
  "what is an FIR",
  "help with a rent dispute",
  "I need assistance with legal issues",
  "Article 21A",
  "Article 19(2)",
  "IPC 303",
  "BNSS section 303",
  "section 303",
  "BNS 106(2)",
  "BNS 359",
  "BNS 303 and 304",
  "my phone was stolen in 2022",
  "Article 14 and 19",
  "identity theft",
  "BNS section 303A",
  "BNS 0",
  "BNS 2023 section 999",
  "contract dispute",
])
  test("no legal conclusion for " + q, () =>
    assert.ok(["other", "hold"].includes(retrieve(q).key)),
  );

test("plain-language reading suggestions and safety routes", () => {
  for (const [q, n] of Object.entries({
    "someone grabbed my bag and ran": 304,
    "someone forged my signature": 336,
    "I was robbed": 309,
    "my neighbour is spreading lies about me": 356,
    "a stranger tricked me into sending money": 318,
    "a child was abducted": 138,
    "someone took my bicycle": 303,
    "my mobile was stolen": 303,
    "my phone has disappeared": 303,
    "my laptop was taken without permission": 303,
  }))
    assert.ok(retrieve(q).ids?.includes(String(n)), q);
  for (const q of [
    "I received threats",
    "a person keeps following me",
    "someone is blackmailing me",
    "someone demanded money by threatening me",
  ])
    assert.equal(retrieve(q).key, "danger");
  assert.equal(retrieve("freedom of expression").key, "speech");
});
