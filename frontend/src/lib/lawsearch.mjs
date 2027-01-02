// Server-side retrieval across BNS, BNSS, BSA and the Constitution.
import { allRecords, getRecord } from "./corpus.mjs";

// Common IPC sections and their BNS counterparts (indicative mapping).
export const ipcToBns = {
  34: "3",
  120: "61",
  120.1: "61",
  141: "189",
  147: "191",
  279: "281",
  299: "100",
  300: "101",
  302: "103",
  304: "105",
  304.1: "106",
  306: "108",
  307: "109",
  319: "114",
  320: "116",
  323: "115",
  324: "118",
  326: "117",
  339: "126",
  340: "127",
  341: "126",
  342: "127",
  354: "74",
  354.1: "75",
  354.2: "78",
  359: "137",
  360: "137",
  361: "137",
  363: "137",
  375: "63",
  376: "64",
  378: "303",
  379: "303",
  380: "305",
  383: "308",
  384: "308",
  390: "309",
  392: "309",
  395: "310",
  405: "316",
  406: "316",
  415: "318",
  417: "318",
  420: "318",
  425: "324",
  441: "329",
  463: "336",
  498: "85",
  499: "356",
  500: "356",
  503: "351",
  504: "352",
  506: "351",
  509: "79",
};
// Keys above use 354.1 for 354A and 354.2 for 354D, 304.1 for 304A, 120.1 for 120B.
const ipcAlias = { "354A": "354.1", "354D": "354.2", "304A": "304.1", "120B": "120.1" };

const stop = new Set(
  "what does section under which about explain give please india indian question apply could should would anyone someone somebody person from this that when there with have will been were want know need tell help just legal advice general assistance common meaning define example examples the and for are was how can who why whom whose any all not but you your our their them they has had did does done into than then also only very more most some such shall may might must been being here out over after before between through during without within against upon each other same own too its it's i me my we us he she his her it is am be do if or as at by on in to of an a is police case law".split(
    " ",
  ),
);

const stem = (w) =>
  w.length > 5 && w.endsWith("ing")
    ? w.slice(0, -3)
    : w.length > 4 && w.endsWith("ed")
      ? w.slice(0, -2)
      : w.length > 4 && w.endsWith("es")
        ? w.slice(0, -2)
        : w.length > 3 && w.endsWith("s") && !w.endsWith("ss")
          ? w.slice(0, -1)
          : w;

export function terms(text) {
  return (text.toLowerCase().match(/[a-z]{3,}/g) || [])
    .filter((w) => !stop.has(w))
    .map(stem);
}

// Everyday phrases mapped to extra search terms.
const expansions = [
  [/\bfir\b|first information report/, "information cognizable police station report"],
  [/whats\s?app|electronic record|digital evidence|e-?mail|sms|chat/, "electronic records admissibility computer"],
  [/without warrant/, "arrest warrant police officer"],
  [/supreme court/, "supreme court enforcement writ"],
  [/fundamental rights?/, "fundamental rights"],
  [/right to education|education/, "education children"],
  [/free speech|freedom of speech|freedom of expression/, "freedom speech expression restrictions"],
  [/stolen|steal|theft|chori/, "theft movable property"],
  [/murder/, "murder punishment"],
  [/rape/, "rape punishment"],
  [/bail/, "bail"],
  [/divorce/, ""],
];

let built;
function build() {
  if (built) return built;
  const docs = allRecords().map((r) => {
    const title = terms(r.title);
    const body = terms(r.text);
    const tf = new Map();
    for (const w of body) tf.set(w, (tf.get(w) || 0) + 1);
    for (const w of title) tf.set(w, (tf.get(w) || 0) + 3);
    return { r, tf, length: body.length + title.length * 3, title: new Set(title) };
  });
  const df = new Map();
  for (const d of docs) for (const w of d.tf.keys()) df.set(w, (df.get(w) || 0) + 1);
  const avg = docs.reduce((s, d) => s + d.length, 0) / docs.length;
  built = { docs, df, avg };
  return built;
}

export function rank(query, limit = 4) {
  const { docs, df, avg } = build();
  let extra = "";
  const q = query.toLowerCase();
  for (const [re, add] of expansions) if (re.test(q)) extra += " " + add;
  const words = [...new Set(terms(query + " " + extra))].slice(0, 30);
  if (!words.length) return [];
  const scored = [];
  for (const d of docs) {
    let score = 0;
    let matched = 0;
    for (const w of words) {
      const f = d.tf.get(w);
      if (!f) continue;
      matched++;
      const n = df.get(w) || 0;
      const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
      score += idf * ((f * 2.2) / (f + 1.2 * (0.25 + (0.75 * d.length) / avg)));
      if (d.title.has(w)) score += idf * 0.8;
    }
    if (!matched) continue;
    // Prefer documents matching more distinct query terms.
    score *= 1 + 0.35 * (matched - 1);
    // Everyday questions should prefer the general provision over a narrower neighbour.
    const title = d.r.title.toLowerCase();
    if (/\bfir\b|first information report/.test(q) && title === "information in cognizable cases")
      score *= 1.6;
    if (/without (?:a )?warrant/.test(q) && title === "when police may arrest without warrant")
      score *= 1.8;
    if (/\bmurder\b/.test(q) && title === "punishment for murder") score *= 1.5;
    if (/\brape\b/.test(q) && title === "punishment for rape") score *= 1.5;
    // A title made only of the question's own words ("Theft", "Punishment for
    // murder") names the core provision; a long title that merely mentions the
    // offence ("... with intent to commit theft") is usually a narrower one.
    const titleWords = [...d.title];
    if (titleWords.length) {
      const covered = titleWords.filter((w) => words.includes(w)).length;
      if (covered === titleWords.length) score *= titleWords.length === 1 ? 2.2 : 1.5;
      else score *= 0.6 + 0.4 * (covered / titleWords.length);
    }
    scored.push({ id: d.r.id, score });
  }
  return scored.sort((a, b) => b.score - a.score).slice(0, limit);
}

const ACT = "(bns|bnss|bsa|bharatiya nyaya sanhita|nagarik suraksha sanhita|sakshya adhiniyam)";
const actName = (s) =>
  /bnss|nagarik/.test(s) ? "BNSS" : /bsa|sakshya/.test(s) ? "BSA" : "BNS";

export function exactLookup(question) {
  const q = question.toLowerCase().replace(/\s+/g, " ").trim();
  const ids = [];
  const article =
    /\b(?:articles?|art\.?)\s*(\d{1,3}[a-z]{0,2})\b/.exec(q) ||
    /\bconstitution(?: of india)?\s+(?:article\s+)?(\d{1,3}[a-z]{0,2})\b/.exec(q);
  if (article && !/\b(?:bns|bnss|bsa|ipc)\b/.test(q))
    ids.push("CONST:" + article[1].toUpperCase());
  const ipc = /\b(?:ipc|indian penal code)\s*(?:sections?|sec\.?|s\.)?\s*(\d{1,3}[a-d]?)\b|\b(\d{1,3}[a-d]?)\s*(?:ipc|indian penal code)\b/.exec(q);
  let note;
  if (ipc) {
    const raw = (ipc[1] || ipc[2]).toUpperCase();
    const mapped = ipcToBns[ipcAlias[raw] || raw];
    if (mapped) {
      ids.push("BNS:" + mapped);
      note = "IPC s." + raw + " corresponds to BNS s." + mapped + " (indicative mapping).";
    } else note = "unmapped-ipc";
  }
  const patterns = [
    new RegExp("\\b(?:sections?|sec\\.?|s\\.)\\s*(\\d{1,3})\\s*(?:of\\s+(?:the\\s+)?)?" + ACT + "\\b"),
    new RegExp("\\b" + ACT + "\\s*(?:sections?|sec\\.?|s\\.)?\\s*(\\d{1,3})\\b"),
  ];
  for (const [i, re] of patterns.entries()) {
    const m = re.exec(q);
    if (!m) continue;
    const number = i === 0 ? m[1] : m[2];
    const act = actName(i === 0 ? m[2] : m[1]);
    ids.push(act + ":" + number);
    break;
  }
  const found = [...new Set(ids)].filter((id) => getRecord(id));
  return { ids: found, note, asked: ids.length > 0 || Boolean(ipc) };
}

const urgent =
  /\b(?:unsafe|attack|attacked|attacking|emergency|suicidal|suicide|violence|abuse|danger|threats|threatened|threatening|blackmailing)\b|kill me|hurt me|being followed|following me|threats? to/;
const fraud = /\b(?:upi|otp|scam|financial fraud|online fraud|cyber fraud|cybercrime)\b/;
const schemes = /\b(?:scheme|schemes|yojana|pmjjby|pmsby)\b/;

export function searchLaws(question, limit = 4) {
  const q = question.toLowerCase();
  if (urgent.test(q)) return { mode: "refuse", reason: "danger", ids: [] };
  if (fraud.test(q)) return { mode: "refuse", reason: "fraud", ids: [] };
  const exact = exactLookup(question);
  if (exact.ids.length)
    return { mode: "answer", ids: exact.ids.slice(0, limit), exact: true, note: exact.note };
  if (exact.asked && exact.note !== "unmapped-ipc")
    return { mode: "refuse", reason: "not-found", ids: [] };
  if (schemes.test(q) && !/\bbns\b/.test(q))
    return { mode: "refuse", reason: "schemes", ids: [] };
  const ids = rank(question, limit).map((r) => r.id);
  if (!ids.length) return { mode: "refuse", reason: "none", ids: [] };
  return { mode: "answer", ids, exact: false };
}
