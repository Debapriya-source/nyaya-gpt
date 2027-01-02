import test from "node:test";
import assert from "node:assert/strict";
import { redactPII, redactText, verhoeffValid, luhnValid } from "../src/lib/redact.mjs";
import { POST } from "../src/app/api/answer/route.js";
import { POST as topicPOST } from "../src/app/api/topic/route.js";

const r = (s) => redactPII(s).text;

test("checksums", () => {
  assert.equal(luhnValid("4111111111111111"), true);
  assert.equal(luhnValid("4111111111111112"), false);
  assert.equal(typeof verhoeffValid("234567890123"), "boolean");
});

test("emails and URLs", () => {
  assert.equal(r("write to person@example.com please"), "write to [EMAIL] please");
  assert.equal(r("mail a.b+c@d.co.in"), "mail [EMAIL]");
  assert.equal(r("see https://example.com/u/9876543210"), "see [URL]");
});

test("Indian phone numbers", () => {
  for (const p of [
    "9876543210",
    "98765 43210",
    "98765-43210",
    "+91 98765 43210",
    "+91-9876543210",
    "+919876543210",
    "0091 9876543210",
    "098765 43210",
    "09876543210",
    "011-23456789",
    "033 2234 5678",
  ])
    assert.equal(r("call me on " + p + " today"), "call me on [PHONE] today", p);
});

test("Aadhaar", () => {
  assert.equal(r("my Aadhaar is 2345 6789 0123"), "my Aadhaar is [AADHAAR]");
  assert.equal(r("aadhaar 2345-6789-0123"), "aadhaar [AADHAAR]");
  assert.equal(r("my aadhaar number is 1234 5678 9012"), "my aadhaar number is [AADHAAR]");
  // Find a bare 12-digit number that passes Verhoeff and starts 2-9.
  let valid;
  for (let n = 200000000000; n < 200000000200; n++) if (verhoeffValid(String(n))) { valid = String(n); break; }
  assert.ok(valid);
  assert.equal(r("number " + valid), "number [AADHAAR]");
  // A bare 12-digit run that fails Verhoeff and has no cue is left alone (could be a case id).
  let invalid;
  for (let n = 200000000000; n < 200000000200; n++) if (!verhoeffValid(String(n))) { invalid = String(n); break; }
  assert.equal(r("case number " + invalid), "case number " + invalid);
});

test("PAN, passport, voter ID, driving licence, vehicle", () => {
  assert.equal(r("PAN ABCDE1234F"), "PAN [PAN]");
  assert.equal(r("my PAN is abcde1234f"), "my PAN is [PAN]");
  assert.equal(r("passport J1234567"), "passport [PASSPORT]");
  assert.equal(r("voter id ABC1234567"), "voter id [VOTER_ID]");
  assert.equal(r("voter ID: WBX1234567"), "voter ID: [VOTER_ID]");
  assert.equal(r("DL WB-01 20110012345"), "DL [DL]");
  assert.equal(r("licence DL-0420110149646"), "licence [DL]");
  for (const v of ["WB 02 AB 1234", "KA01AB1234", "DL-3C-AB-1234", "DL 3C AB 1234", "22 BH 1234 AA"])
    assert.equal(r("my car " + v + " was stolen"), "my car [VEHICLE] was stolen", v);
});

test("IFSC, bank account, UPI, card", () => {
  assert.equal(r("IFSC SBIN0001234 account number 123456789012"), "IFSC [IFSC] account number [ACCOUNT]");
  assert.equal(r("account no. 1234 5678 9012 34"), "account no. [ACCOUNT]");
  assert.equal(r("pay to rahul@oksbi"), "pay to [UPI]");
  assert.equal(r("UPI id 9876543210@ybl"), "UPI id [UPI]");
  assert.equal(r("card 4111 1111 1111 1111"), "card [CARD]");
  assert.equal(r("card 4111-1111-1111-1111"), "card [CARD]");
  // Fails Luhn: not treated as a card.
  assert.doesNotMatch(r("card 4111 1111 1111 1112"), /\[CARD\]/);
});

test("pincodes only next to an address", () => {
  assert.equal(r("I live at 12 Park Street, Kolkata 700016"), "I live at 12 Park Street, Kolkata [PINCODE]");
  assert.equal(r("pin code 700001"), "pin code [PINCODE]");
  assert.equal(r("pincode 110001"), "pincode [PINCODE]");
  assert.equal(r("the figure 700016 appears"), "the figure 700016 appears");
});

test("names only with a reliable cue", () => {
  assert.equal(r("my name is Rahul Sharma and I was cheated"), "my name is [NAME] and I was cheated");
  assert.equal(r("my name is rahul sharma"), "my name is [NAME]");
  assert.equal(r("My name is Md. Salim"), "My name is [NAME]");
  assert.equal(r("I am Rahul and the police took my phone"), "I am [NAME] and the police took my phone");
  assert.equal(r("Mr. Anil Kumar cheated me"), "Mr. [NAME] cheated me");
  assert.equal(r("Mrs Sita Devi was denied pension"), "Mrs [NAME] was denied pension");
  assert.equal(r("Shri Bimal Roy"), "Shri [NAME]");
  assert.equal(r("Smt. Lata"), "Smt. [NAME]");
  assert.equal(r("my husband Suresh beat me"), "my husband [NAME] beat me");
  assert.equal(r("my wife Priya filed a case"), "my wife [NAME] filed a case");
  assert.equal(r("Dr. A. P. Sen signed"), "Dr. [NAME] signed");
  for (const s of [
    "I am a tenant and I am facing eviction",
    "I am Indian citizen",
    "I am from West Bengal",
    "I am not a lawyer",
    "I am the complainant",
    "I am 30",
    "my husband is a drunkard",
    "my father died in 2020",
    "my brother and I",
    "This is urgent",
    "called me names",
  ])
    assert.equal(r(s), s, s);
});

test("legal references are not redacted", () => {
  for (const s of [
    "What is the punishment for theft under section 303 BNS?",
    "Article 21 and section 103 BNS",
    "Article 21A",
    "Article 370",
    "Constitution of India Article 14",
    "under Article 226",
    "BNSS s.173",
    "BSA s.63",
    "IPC section 420",
    "IPC 498A",
    "u/s 420 IPC",
    "Section 66A IT Act",
    "Section 138 NI Act",
    "CrPC section 154",
    "Order 7 Rule 11 CPC",
    "Section 302 IPC corresponds to BNS 103",
    "AIR 1978 SC 597",
    "(2020) 5 SCC 1",
    "2020 SCC OnLine SC 123",
    "Criminal Appeal No. 1234 of 2019",
    "W.P. No. 12345 of 2020",
    "SLP (Crl) No. 1234 of 2021",
    "FIR No. 123/2021",
    "CNR WBCO010012342021",
    "Act 45 of 1860",
    "BNS 2023",
    "I paid Rs 1,00,000 on 12/03/2020 and I am 25 years old",
    "amount of 500000 rupees",
    "Rs 250000",
    "income 1200000 per year",
    "dated 01.01.2024",
    "15 August 1947",
    "aged 65 years",
    "cheque no 123456",
    "in 2024",
  ])
    assert.equal(r(s), s, s);
});

test("redaction result reports whether anything changed", () => {
  assert.deepEqual(redactPII("what is theft?"), { text: "what is theft?", redacted: false, types: [] });
  const out = redactPII("email me at x@example.com or call 9876543210");
  assert.equal(out.redacted, true);
  assert.deepEqual(out.types, ["EMAIL", "PHONE"]);
  assert.equal(redactText("call 9876543210"), "call [PHONE]");
  assert.equal(redactPII(redactText("call 9876543210")).redacted, false, "idempotent");
});

// ---- route level ----
const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
let ip = 0;
function post(body, headers = {}) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + CODE,
      "x-forwarded-for": "10.9.0." + ++ip,
      ...headers,
    },
    body: JSON.stringify(body),
  });
}
const sse = (text) =>
  new Response("data: " + JSON.stringify({ choices: [{ delta: { content: text } }] }) + "\n\ndata: [DONE]\n\n", {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
async function events(res) {
  return (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
}

test("the payload sent to the LLM has the question redacted, and the response says so", async () => {
  const original = globalThis.fetch;
  let sent;
  const logs = [];
  const origLog = [console.log, console.error, console.warn, console.info];
  for (const k of ["log", "error", "warn", "info"]) console[k] = (...a) => logs.push(a.join(" "));
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return sse("Theft is punishable under BNS s.303.");
  };
  try {
    const question =
      "What is theft? My phone 98765 43210, email person@example.com, Aadhaar 2345 6789 0123, PAN ABCDE1234F";
    const out = await events(await POST(post({ question })));
    const payload = JSON.stringify(sent);
    for (const secret of ["98765", "person@example.com", "2345 6789 0123", "ABCDE1234F"])
      assert.ok(!payload.includes(secret), "leaked " + secret);
    const user = sent.messages.at(-1).content;
    assert.match(user, /\[PHONE\]/);
    assert.match(user, /\[EMAIL\]/);
    assert.match(user, /\[AADHAAR\]/);
    assert.match(user, /\[PAN\]/);
    assert.match(user, /What is theft\?/);
    assert.equal(out[0].type, "meta");
    assert.equal(out[0].redacted, true);
    assert.equal(out.at(-1).type, "done");
    assert.equal(out.at(-1).redacted, true);
    assert.ok(!logs.join("\n").includes("98765"));
  } finally {
    globalThis.fetch = original;
    [console.log, console.error, console.warn, console.info] = origLog;
  }
});

test("a plain legal question is sent unchanged and carries no redaction flag", async () => {
  const original = globalThis.fetch;
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return sse("Theft is punishable under BNS s.303.");
  };
  try {
    for (const q of [
      "What is the punishment for theft under section 303 BNS?",
      "Article 21 and section 103 BNS",
      "Explain AIR 1978 SC 597",
    ]) {
      const out = await events(await POST(post({ question: q })));
      assert.ok(sent.messages.at(-1).content.endsWith("Question: " + q), sent.messages.at(-1).content);
      assert.equal(out[0].redacted, undefined);
      assert.equal(out.at(-1).redacted, undefined);
    }
  } finally {
    globalThis.fetch = original;
  }
});

test("signed-in history is redacted before it reaches the LLM", async () => {
  const original = globalThis.fetch;
  const saved = { url: process.env.SUPABASE_URL, key: process.env.SUPABASE_ANON_KEY, pub: process.env.NEXT_PUBLIC_SUPABASE_URL, pubk: process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY };
  let sent;
  globalThis.fetch = async (url, init = {}) => {
    url = String(url);
    if (url.includes("/auth/v1/user")) return Response.json({ id: "user-1" });
    if (url.includes("/chat/completions")) {
      sent = JSON.parse(init.body);
      return sse("A second theft conviction is punished more severely under BNS s.303.");
    }
    throw Error("unexpected fetch " + url);
  };
  try {
    const out = await events(
      await POST(
        post(
          {
            question: "what about a second offence?",
            history: [
              {
                question: "What is the punishment for theft? My name is Rahul Sharma, call 9123456780",
                answer: "Theft is punished under BNS s.303. You can be reached at rahul@example.com.",
              },
            ],
          },
          { "x-supabase-authorization": "Bearer aaa.bbb.ccc" },
        ),
      ),
    );
    assert.ok(sent, JSON.stringify(out));
    const payload = JSON.stringify(sent.messages);
    for (const secret of ["Rahul", "Sharma", "9123456780", "rahul@example.com"])
      assert.ok(!payload.includes(secret), "leaked " + secret);
    assert.match(payload, /BNS s\.303/);
    assert.equal(out.at(-1).redacted, true);
  } finally {
    globalThis.fetch = original;
    void saved;
  }
});

test("topic classifier sends redacted text to the provider", async () => {
  const original = globalThis.fetch;
  process.env.GROQ_MODEL = process.env.GROQ_MODEL || "test-model";
  let sent;
  globalThis.fetch = async (url, init) => {
    sent = JSON.parse(init.body);
    return Response.json({ choices: [{ message: { content: "other" } }] });
  };
  try {
    const res = await topicPOST(
      new Request("http://localhost/api/topic", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer " + CODE },
        body: JSON.stringify({ question: "my name is Rahul, PAN ABCDE1234F, phone 9876543210, Article 21" }),
      }),
    );
    assert.equal(res.status, 200);
    const payload = JSON.stringify(sent);
    for (const secret of ["Rahul", "ABCDE1234F", "9876543210"]) assert.ok(!payload.includes(secret), secret);
    assert.match(payload, /Article 21/);
  } finally {
    globalThis.fetch = original;
  }
});

test("business names, domains and ordinary words are not treated as personal details", () => {
  for (const s of [
    "and this name is taken and I cannot use it now, so what can I do for this?",
    "My startup name is Nyaya and someone copied it",
    "The domain name is example.in",
    "Someone registered nyaya.com before me",
    "I wanted https://example.in but it was taken",
    "See www.example.in.",
    "I am Founder of a startup",
    "I am Frustrated",
    "This is Unfair",
    "This is NyayaGPT",
    "This is Nyaya, my startup",
    "I started a company named Nyaya",
  ]) {
    const out = redactPII(s);
    assert.equal(out.text, s, s);
    assert.equal(out.redacted, false, s);
  }
});

test("personal identifiers are still hidden alongside business and domain names", () => {
  assert.equal(
    r("My name is Rahul and my startup name is Nyaya"),
    "My name is [NAME] and my startup name is Nyaya",
  );
  assert.equal(r("This is Rahul Sharma"), "This is [NAME]");
  assert.equal(r("I am Priya"), "I am [NAME]");
  assert.equal(
    r("My profile is https://example.com/users/rahul"),
    "My profile is [URL]",
  );
  assert.equal(
    r("Open https://example.com/?token=secret123"),
    "Open [URL]",
  );
  assert.equal(
    r("example.in copied my site; mail me at person@example.com or 9876543210"),
    "example.in copied my site; mail me at [EMAIL] or [PHONE]",
  );
});

test("phase-two name detection redacts standalone Indian names, Devanagari names and Indian digits", () => {
  assert.equal(r("Rahul Sharma took my money"), "[NAME] took my money");
  assert.equal(r("I spoke to Adv. Meera Nair yesterday"), "I spoke to Adv. [NAME] yesterday");
  assert.equal(r("Please check if Priya Verma can file a case"), "Please check if [NAME] can file a case");
  assert.equal(r("राहुल शर्मा ने मेरे पैसे ले लिए"), "[NAME] ने मेरे पैसे ले लिए");
  assert.equal(r("मेरा नाम अमित गुप्ता है"), "मेरा नाम [NAME] है");
  assert.equal(r("मेरा नंबर ९८७६५४३२१० है"), "मेरा नंबर [PHONE] है");
  assert.equal(r("আমার নম্বর ৯৮৭৬৫৪৩২১০"), "আমার নম্বর [PHONE]");
  assert.equal(r("आधार २३४५ ६७८९ ०१२३"), "आधार [AADHAAR]");
});

test("phase-two name detection preserves acts, courts, places, companies, brands and landmark cases", () => {
  for (const s of [
    "Bharatiya Nyaya Sanhita section 303",
    "Consumer Protection Act 2019",
    "Supreme Court of India and Calcutta High Court",
    "I live in West Bengal near New Delhi",
    "Amazon and Flipkart refused my refund",
    "Bajaj Allianz and Tata Motors denied my claim",
    "Indira Gandhi National Widow Pension Scheme",
    "Pradhan Mantri Kisan Samman Nidhi",
    "Kesavananda Bharati v. State of Kerala",
    "Maneka Gandhi judgment on Article 21",
    "Check myscheme.gov.in and ipindia.gov.in",
  ]) {
    assert.equal(r(s), s, s);
  }
});
