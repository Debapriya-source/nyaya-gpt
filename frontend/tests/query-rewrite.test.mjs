import test from "node:test";
import assert from "node:assert/strict";
import {
  detectLanguage,
  languageInstruction,
  normalizeRewrite,
  filterRelevantRecords,
} from "../src/lib/query-rewrite.mjs";

const CODE = "pilot-access-code-for-tests";
process.env.GROQ_API_KEY = "test-key-not-real";
process.env.NYAYA_ACCESS_CODE = CODE;
delete process.env.LLM_API_KEY;
delete process.env.LLM_BASE_URL;
delete process.env.LLM_MODEL;
delete process.env.GEMINI_API_KEY;
const { POST } = await import("../src/app/api/answer/route.js");

let ip = 0;
function post(body) {
  return new Request("http://localhost/api/answer", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Bearer " + CODE,
      "x-forwarded-for": "10.55.0." + ++ip,
    },
    body: JSON.stringify(body),
  });
}
async function events(res) {
  return (await res.text()).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
}
function sse(text) {
  return new Response(
    "data: " + JSON.stringify({ choices: [{ delta: { content: text } }] }) + "\n\ndata: [DONE]\n\n",
    { status: 200, headers: { "content-type": "text/event-stream" } },
  );
}

test("detectLanguage identifies Indian scripts, Marathi, Hinglish and English", () => {
  assert.equal(detectLanguage("पुलिस मेरी FIR दर्ज नहीं कर रही है"), "Hindi");
  assert.equal(detectLanguage("पोलिस माझी तक्रार नोंदवत नाही आहे"), "Marathi");
  assert.equal(detectLanguage("পুলিশ আমার এফআইআর নিচ্ছে না"), "Bengali");
  assert.equal(detectLanguage("காவல்துறை என் புகாரை ஏற்க மறுக்கிறது"), "Tamil");
  assert.equal(detectLanguage("పోలీసులు నా ఫిర్యాదు తీసుకోవడం లేదు"), "Telugu");
  assert.equal(detectLanguage("પોલીસ મારી ફરિયાદ નોંધતી નથી"), "Gujarati");
  assert.equal(detectLanguage("ಪೊಲೀಸರು ನನ್ನ ದೂರನ್ನು ಸ್ವೀಕರಿಸುತ್ತಿಲ್ಲ"), "Kannada");
  assert.equal(detectLanguage("പോലീസ് എന്റെ പരാതി സ്വീകരിക്കുന്നില്ല"), "Malayalam");
  assert.equal(detectLanguage("ਪੁਲਿਸ ਮੇਰੀ ਸ਼ਿਕਾਇਤ ਦਰਜ ਨਹੀਂ ਕਰ ਰਹੀ"), "Punjabi");
  assert.equal(detectLanguage("ପୋଲିସ ମୋର ଅଭିଯୋଗ ଗ୍ରହଣ କରୁନାହିଁ"), "Odia");
  assert.equal(detectLanguage("پولیس میری شکایت درج نہیں کر رہی"), "Urdu");
  assert.equal(detectLanguage("Police mera FIR nahi likh rahi hai, kya karna chahiye?"), "Hinglish");
  assert.equal(detectLanguage("What is the punishment for theft?"), "English");
  assert.equal(languageInstruction("English"), "");
  assert.match(languageInstruction("Hindi"), /Answer in Hindi/);
  assert.match(languageInstruction("Bengali"), /Keep all legal section citations.*in English/);
});

test("filterRelevantRecords drops niche off-topic acts like Customs Act for e-commerce disputes", () => {
  const rewrite = normalizeRewrite(
    {
      issues: ["missing item in e-commerce delivery", "deficiency in service"],
      acts: ["Consumer Protection Act, 2019", "Sale of Goods Act, 1930"],
      queries: ["Consumer Protection Act 2019 complaint District Commission"],
      language: "English",
      isScheme: false,
      needsWeb: false,
    },
    "Missing item in my Amazon parcel",
  );
  const candidates = [
    {
      id: "CUSTOMS:23",
      act: "Customs Act, 1962",
      actFullName: "Customs Act, 1962",
      number: "23",
      title: "Remission of duty on lost, destroyed or abandoned goods",
      text: "Where it is shown to the satisfaction of the Assistant Commissioner of Customs that any imported goods have been lost or destroyed...",
      rrfScore: 0.05,
    },
    {
      id: "CPA:35",
      act: "Consumer Protection Act, 2019",
      actFullName: "Consumer Protection Act, 2019",
      number: "35",
      title: "Manner in which complaint shall be made",
      text: "A complaint in relation to any goods sold or delivered or any service provided may be filed with a District Commission...",
      rrfScore: 0.04,
    },
  ];
  const filtered = filterRelevantRecords(candidates, rewrite, "Missing item in my Amazon parcel");
  assert.equal(filtered.filteredOut, 1);
  assert.equal(filtered.records.length, 1);
  assert.equal(filtered.records[0].id, "CPA:35");
});

test("rewrite runs multi-query hybrid search, translates non-English queries, hides unused citations, and uses at most 2 LLM calls", async () => {
  const original = globalThis.fetch;
  let llmCalls = 0;
  const hybridQueries = [];
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u.includes("/chat/completions")) {
      llmCalls++;
      const body = JSON.parse(init.body);
      if (!body.stream) {
        return Response.json({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  issues: ["police refusal to register FIR"],
                  acts: ["Bharatiya Nagarik Suraksha Sanhita, 2023"],
                  queries: [
                    "BNSS section 173 police refusal to register FIR Superintendent of Police",
                    "BNSS section 175 Magistrate order police investigation",
                    "cognizable offence FIR registration refusal remedy India",
                  ],
                  language: "Hindi",
                  isScheme: false,
                  needsWeb: false,
                }),
              },
            },
          ],
        });
      }
      assert.match(body.messages[0].content, /Answer in Hindi/);
      // Answer cites only BNSS s.173, not the other retrieved record.
      return sse("BNSS s.173 के तहत यदि थाना प्रभारी FIR दर्ज करने से मना करे, तो आप SP को लिखित शिकायत भेज सकते हैं।");
    }
    if (u.includes("/functions/v1/hybrid-search")) {
      const body = JSON.parse(init.body);
      hybridQueries.push(body.query);
      return Response.json({
        records: [
          {
            id: "BNSS:173",
            act_name: "BNSS",
            act_full_name: "Bharatiya Nagarik Suraksha Sanhita, 2023",
            section_number: "173",
            title: "Information in cognizable cases",
            text: "Every information relating to the commission of a cognizable offence... aggrieved by refusal may send substance in writing to Superintendent of Police.",
            source: "local",
            rrf_score: 0.04,
          },
          {
            id: "BNSS:175",
            act_name: "BNSS",
            act_full_name: "Bharatiya Nagarik Suraksha Sanhita, 2023",
            section_number: "175",
            title: "Police officer's power to investigate cognizable case",
            text: "Any officer in charge of a police station may investigate any cognizable case...",
            source: "local",
            rrf_score: 0.03,
          },
        ],
      });
    }
    return Response.json([]);
  };
  try {
    const out = await events(await POST(post({ question: "पुलिस मेरी FIR दर्ज नहीं कर रही है, मैं क्या करूं?" })));
    const done = out.find((e) => e.type === "done");
    assert.ok(done);
    assert.equal(llmCalls, 2);
    assert.equal(hybridQueries.length, 3);
    // Only BNSS s.173 was cited in the answer; unused BNSS s.175 is hidden.
    assert.deepEqual(done.citations.map((c) => c.id), ["BNSS:173"]);
  } finally {
    globalThis.fetch = original;
  }
});

test("thin or empty retrieval provides labelled general guidance instead of dead-ending", async () => {
  const original = globalThis.fetch;
  let sentSystem = "";
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u.includes("/chat/completions")) {
      const body = JSON.parse(init.body);
      if (!body.stream) {
        return Response.json({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  issues: ["airline lost checked baggage compensation"],
                  acts: ["Carriage by Air Act, 1972"],
                  queries: ["DGCA passenger charter lost baggage compensation India"],
                  language: "English",
                  isScheme: false,
                  needsWeb: true,
                }),
              },
            },
          ],
        });
      }
      sentSystem = body.messages[0].content;
      return sse("General guidance: file a Property Irregularity Report at the airport baggage desk and escalate on AirSewa.");
    }
    return Response.json({ records: [] });
  };
  try {
    const out = await events(await POST(post({ question: "My airline lost my checked baggage on a domestic flight" })));
    const done = out.find((e) => e.type === "done");
    assert.ok(done, "should not refuse with dead-end");
    assert.equal(done.generalGuidance, true);
    assert.deepEqual(done.citations, []);
    assert.match(sentSystem, /general guidance/i);
  } finally {
    globalThis.fetch = original;
  }
});
