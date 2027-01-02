import test from "node:test";
import assert from "node:assert/strict";
import { searchLaws, exactLookup } from "../src/lib/lawsearch.mjs";
import { getRecord } from "../src/lib/corpus.mjs";
import { parseMarkdown } from "../src/lib/markdown.mjs";

test("exact citation lookup resolves act-qualified references", () => {
  assert.deepEqual(exactLookup("section 173 BNSS").ids, ["BNSS:173"]);
  assert.deepEqual(exactLookup("Article 21").ids, ["CONST:21"]);
  assert.deepEqual(exactLookup("s.303 BNS").ids, ["BNS:303"]);
  assert.deepEqual(exactLookup("BSA section 63").ids, ["BSA:63"]);
  assert.deepEqual(exactLookup("article 21A").ids, ["CONST:21A"]);
  const ipc = exactLookup("IPC 378");
  assert.deepEqual(ipc.ids, ["BNS:303"]);
  assert.match(ipc.note, /IPC s\.378 corresponds to BNS s\.303/);
});

test("multi-act retrieval ranks the expected provisions", () => {
  const top = (q) => searchLaws(q).ids?.[0];
  assert.equal(top("how to file FIR"), "BNSS:173");
  assert.equal(top("police arrested me without warrant"), "BNSS:35");
  assert.equal(top("is WhatsApp chat valid evidence"), "BSA:63");
  assert.equal(top("right to education"), "CONST:21A");
  assert.equal(top("freedom of speech limits"), "CONST:19");
  assert.equal(top("phone stolen"), "BNS:303");
  assert.equal(searchLaws("online UPI fraud").mode, "refuse");
  assert.equal(top("murder punishment"), "BNS:103");
  assert.equal(top("rape punishment"), "BNS:64");
  assert.equal(top("can I approach supreme court for fundamental rights"), "CONST:32");
});

test("corpus records carry act, number, title and source URL", () => {
  for (const id of ["BNSS:173", "BNSS:35", "BSA:63", "CONST:14", "CONST:19", "CONST:21", "CONST:21A", "CONST:32"]) {
    const r = getRecord(id);
    assert.ok(r, id);
    assert.ok(r.title.length > 3, id);
    assert.ok(r.text.length > 40, id);
    assert.match(r.url, /^https:\/\//);
  }
});

test("markdown parser keeps bold, lists and paragraphs as data", () => {
  const blocks = parseMarkdown("Hello **there**.\n\n- one\n- two\n\n1. first");
  assert.equal(blocks[0].type, "p");
  assert.equal(blocks[0].lines[0][1].bold, true);
  assert.equal(blocks[1].type, "list");
  assert.equal(blocks[1].ordered, false);
  assert.equal(blocks[2].ordered, true);
});

test("the core provision ranks first for everyday offence questions", () => {
  const top = (q) => searchLaws(q).ids?.[0];
  assert.equal(top("What is the punishment for theft?"), "BNS:303");
  assert.equal(top("theft"), "BNS:303");
  assert.equal(top("what is the punishment for cheating"), "BNS:318");
  assert.equal(top("punishment for robbery"), "BNS:309");
  assert.equal(top("punishment for defamation"), "BNS:356");
  // Earlier expectations still hold.
  assert.equal(top("punishment for murder"), "BNS:103");
  assert.equal(top("phone stolen"), "BNS:303");
});
