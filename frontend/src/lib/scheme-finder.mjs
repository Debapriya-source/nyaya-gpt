// Client-safe deterministic intent detection and filter extraction. No model calls.
import { ageFromDob } from "./scheme-eligibility.mjs";

const STATES = [
  ["Andaman and Nicobar Islands", "andaman(?: and| &) nicobar(?: islands)?|andaman", "AN"],
  ["Andhra Pradesh", "andhra pradesh|andhra|आंध्र प्रदेश", "AP"],
  ["Arunachal Pradesh", "arunachal pradesh|arunachal", "AR"],
  ["Assam", "assam|असम", "AS"],
  ["Bihar", "bihar|बिहार", "BR"],
  ["Chandigarh", "chandigarh", "CH"],
  ["Chhattisgarh", "chhattisgarh|chattisgarh", "CG"],
  ["Dadra and Nagar Haveli and Daman and Diu", "dadra and nagar haveli and daman and diu|daman and diu|dadra", ""],
  ["Delhi", "new delhi|delhi|दिल्ली", "DL"],
  ["Goa", "goa", "GA"],
  ["Gujarat", "gujarat|गुजरात", "GJ"],
  ["Haryana", "haryana|हरियाणा", "HR"],
  ["Himachal Pradesh", "himachal pradesh|himachal", "HP"],
  ["Jammu and Kashmir", "jammu and kashmir|jammu & kashmir|jammu|kashmir|j&k", "JK|J&K"],
  ["Jharkhand", "jharkhand|झारखंड", "JH"],
  ["Karnataka", "karnataka|कर्नाटक", "KA"],
  ["Kerala", "kerala|केरल", "KL"],
  ["Ladakh", "ladakh", "LA"],
  ["Lakshadweep", "lakshadweep", "LD"],
  ["Madhya Pradesh", "madhya pradesh|मध्य प्रदेश", "MP"],
  ["Maharashtra", "maharashtra|महाराष्ट्र", "MH"],
  ["Manipur", "manipur", "MN"],
  ["Meghalaya", "meghalaya", "ML"],
  ["Mizoram", "mizoram", "MZ"],
  ["Nagaland", "nagaland", "NL"],
  ["Odisha", "odisha|orissa|ओडिशा", "OD"],
  ["Puducherry", "puducherry|pondicherry", "PY"],
  ["Punjab", "punjab|पंजाब", "PB"],
  ["Rajasthan", "rajasthan|राजस्थान", "RJ"],
  ["Sikkim", "sikkim", "SK"],
  ["Tamil Nadu", "tamil nadu|tamilnadu", "TN"],
  ["Telangana", "telangana", "TS|TG"],
  ["Tripura", "tripura", "TR"],
  ["Uttar Pradesh", "uttar pradesh|उत्तर प्रदेश", "UP"],
  ["Uttarakhand", "uttarakhand|uttaranchal", ""],
  ["West Bengal", "west bengal|bengal|पश्चिम बंगाल", "WB"],
];
export const SCHEME_STATES = STATES.map(([name]) => name);

export const SCHEME_TOPICS = [
  { id: "scholarship", re: /\b(?:scholarships?|fellowships?|chha?travrit+i)\b|छात्रवृत्ति/iu, terms: "scholarship|fellowship|stipend", q: "scholarship" },
  { id: "pension", re: /\b(?:pensions?|pensan|pemshan)\b|पेंशन/iu, terms: "pension|maan.?dhan|retirement", q: "pension" },
  { id: "loan", re: /\b(?:loans?|karz[ah]?|karja|mudra)\b|लोन|ऋण/iu, terms: "loans?|credit|lending", q: "loan" },
  { id: "subsidy", re: /\b(?:subsid(?:y|ies|ised|ized)|anudan)\b|सब्सिडी/iu, terms: "subsid|financial assistance", q: "subsidy" },
  { id: "allowance", re: /\b(?:bhat+a|bhat+e|allowances?)\b|भत्ता/iu, terms: "allowance|financial assistance|cash assistance", q: "" },
];

const B = "\\b";
const words = (pattern) => B + "(?:" + pattern + ")" + B;
const DIRECT_RE = new RegExp([
  words("schemes?|yojana\\w*|yojna\\w*|bhat+a|bhat+e|pensions?|pensan|scholarships?|chha?travrit+i|subsid(?:y|ies|ised|ized)|loans?|benefits?|welfare|stipends?|financial (?:aid|assistance|support|help)|(?:government|govt\\.?) (?:help|aid|support|assistance|programmes?|programs?)|sarkari (?:madad|sahayata|help|suvidha\\w*)|sarkar (?:se|ki) (?:madad|help|sahayata)"),
  words("pm[ -]?(?:kisan|awas|mudra|svanidhi)|pmkisan|pmjjby|pmsby|pmfby|ayushman|mudra|kisan samman|atal pension|sukanya samriddhi"),
  words("what (?:other |government )?(?:help|support|assistance|aid) (?:can|could|may|will|do) (?:i|we) (?:get|receive|apply)"),
  words("(?:what|which|any) (?:help|support|assistance) (?:is )?available (?:for|to) (?:me|us)"),
  words("(?:kaunsi|kaun si|konsi|kya|kuch) (?:sarkari )?(?:madad|sahayata) (?:mil\\w*|hai)"),
  "योजना|भत्ता|पेंशन|छात्रवृत्ति|सब्सिडी|सरकारी मदद|सरकारी सहायता",
].join("|"), "iu");

const SUPPORT = [
  {
    id: "domestic-violence",
    re: /\b(?:domestic (?:violence|abuse)|(?:husband|in.laws?|spouse) (?:beats?|hits?|abuses?|abused|beat|hit) me|gharelu hinsa|one stop cent(?:re|er))\b|घरेलू हिंसा/iu,
    match: /domestic violence|women in distress|violence against women|women.*difficult circumstances|swadhar/i,
    ids: ["whl-181"],
  },
  {
    id: "crop-loss",
    re: /\b(?:crops?|fasal|kheti)\b[^.?!]{0,60}\b(?:loss(?:es)?|lost|damag\w*|destroy\w*|fail\w*|ruin\w*|barbad|barbadi|nuksan|flood\w*)\b|\b(?:loss(?:es)?|lost|damag\w*|destroy\w*|ruin\w*)\b[^.?!]{0,40}\b(?:crops?|fasal)\b|फसल[^.?!]{0,30}(?:नुकसान|बर्बाद)/iu,
    match: /crop insurance|fasal bima|crop (?:loss|damage)|loss of crops?|crops? (?:damaged|destroyed)|damaged crops?/i,
    ids: ["pmfby"],
  },
];

export function classifySchemeIntent(question) {
  const original = String(question || "");
  const cleaned = original
    .replace(/\b(?:ponzi|pyramid|fraud(?:ulent)?|fake|scam)\s+schemes?\b/gi, " ")
    .replace(/\bscheme\s+(?:to|for)\s+(?:cheat|defraud|steal)\b/gi, " ")
    .replace(/\bbenefit\s+of\s+(?:the\s+)?doubt\b/gi, " ")
    .replace(/\bchild welfare committee\b/gi, " ")
    .replace(/\b(?:do not|don't|dont|no)\s+(?:want|need)\s+(?:any\s+)?(?:schemes?|loans?)\b/gi, " ");
  const support = SUPPORT.find((s) => s.re.test(original));
  if (DIRECT_RE.test(cleaned)) return { triggered: true, kind: "direct", support: support?.id || null };
  if (support) return { triggered: true, kind: "support", support: support.id };
  return { triggered: false, kind: null, support: null };
}

export const supportRule = (id) => SUPPORT.find((s) => s.id === id) || null;

const AMBIGUOUS = new Set(["AS", "AN", "LA", "CH", "TR", "ML", "MN", "HR", "GA", "SK", "AR"]);

function extractState(text) {
  const found = [];
  for (const [name, aliases, abbreviations] of STATES) {
    const m = new RegExp("(?:^|[^a-z])(" + aliases + ")(?=$|[^a-z])", "i").exec(text);
    if (m) found.push({ name, index: m.index });
    for (const ab of abbreviations ? abbreviations.split("|") : []) {
      for (const hit of text.matchAll(new RegExp(ab, "gi"))) {
        const start = hit.index;
        const end = start + hit[0].length;
        if (/[A-Za-z0-9]/.test(text[start - 1] || "") || /[A-Za-z0-9]/.test(text[end] || "")) continue;
        const before = text.slice(Math.max(0, start - 25), start);
        const after = text.slice(end);
        const located =
          /\b(?:in|from|of|at|within)\s*$/i.test(before) ||
          /^\s*(?:state|me|mein|ke|ki|ka|government|govt|sarkar)\b/i.test(after);
        const upper = hit[0] === ab;
        if (located && (upper || !AMBIGUOUS.has(ab))) {
          found.push({ name, index: start });
        } else if (upper && !AMBIGUOUS.has(ab)) {
          if (ab === "UP" && /\b(?:set|sign|pick|give|grow|show|follow|keep|look|end|bring|take|fill|make|open|back|shut|stand|get|go|save|turn)\s*$/i.test(before)) continue;
          found.push({ name, index: start });
        }
      }
    }
  }
  found.sort((a, b) => a.index - b.index);
  return found[0]?.name || "";
}

export function extractSchemeFilters(question) {
  const text = String(question || "").replace(/[’‘]/g, "'");
  const q = text.toLowerCase();
  const out = {};
  const state = extractState(text);
  if (state) out.state = state;

  const agePatterns = [
    /\b(?:my age is|my age[: ]|age\s*(?:is|:|=)|aged)\s*(\d{1,3})\b/i,
    /\b(?:meri|mera)\s+(?:umar|umr|age)\s*(?:hai|is|:)?\s*(\d{1,3})\b/i,
    /\b(\d{1,3})\s*[- ]?(?:years?|yrs?|yr)[- ]?(?:old|of age)\b/i,
    /\b(?:i am|i'm|im)\s+(?:now\s+|only\s+)?(?:a\s+)?(\d{1,3})\b(?!\s*(?:%|lakh|lac|rupees|months?|weeks?|days?|km|percent|years? (?:ago|of experience)))/i,
    /\b(\d{1,3})\s*[- ]?(?:saal|sal)\s*(?:ka|ki|ke)?\b/i,
    /(\d{1,3})\s*(?:वर्ष|साल)/u,
  ];
  for (const re of agePatterns) {
    const m = re.exec(text);
    if (m && Number(m[1]) <= 120) {
      out.age = Number(m[1]);
      break;
    }
  }

  const self = (nouns) => new RegExp(
    "\\b(?:i am|i'm|im|as a)\\s+(?:an?\\s+)?(?:\\d{1,3}[ -]?(?:years?[ -]old|yrs?)[ -]?)?(?:" + nouns + ")\\b",
  );
  const female = /\b(?:women|woman|females?|girls?|widow(?:ed|s)?|vidhwa|vidhva|mahila(?:on)?|aurat|ladki(?:yon)?|pregnant|mother)\b|महिला|विधवा/u.test(q);
  const male = /\b(?:men|man|males?|boys?|widower)\b|पुरुष/u.test(q);
  if (/\btransgender\b/.test(q)) out.gender = "another_gender";
  else if (self("woman|female|girl|lady|mother|widow").test(q)) out.gender = "woman";
  else if (self("man|male|boy|father|widower").test(q)) out.gender = "man";
  else if (female && !male) out.gender = "woman";
  else if (male && !female) out.gender = "man";

  if (/\b(?:farmers?|farming|kisan(?:on)?|kisaan|fasal|crops?|agricultur(?:e|al))\b|किसान/u.test(q)) out.status = "farmer";
  else if (/\b(?:unemployed|unemployment|jobless|job[ -]?seekers?|lost my job|out of work|berozgar\w*)\b|बेरोजगार/u.test(q)) out.status = "unemployed";
  else if (/\b(?:students?|vidyarthi|college|scholarships?)\b|छात्र|विद्यार्थी/u.test(q)) out.status = "student";
  else if (/\b(?:self[ -]employed|entrepreneurs?|street vendor|small business)\b/.test(q)) out.status = "self_employed";
  else if (/\b(?:retired|senior citizens?|elderly)\b/.test(q)) out.status = "retired";

  if (/\b(?:widow(?:ed|s)?|vidhwa|vidhva)\b|विधवा/u.test(q)) out.widow = true;
  if (/\b(?:not disabled|no disability)\b/.test(q)) out.disability = "no";
  else if (/\b(?:disabled|disabilit(?:y|ies)|divyang\w*|viklang\w*|handicapped|pwds?)\b|दिव्यांग|विकलांग/u.test(q)) out.disability = "yes";

  // Remove references to the Supreme Court before reading SC as a social category.
  const categoryText = text
    .replace(/\bSC\s+(?:judg(?:e)?ment|ruling|order|held|said)\b|\b(?:before|by)\s+(?:the\s+)?SC\b/g, " ")
    .replace(/\b(?:19|20)\d{2}\s+SC\b/gi, " ");
  const has = (ab, full) => {
    if (new RegExp(full, "i").test(categoryText)) return true;
    const re =
      "\\b(?:i am|i'm|im|we are|belong(?:s)? to|category|caste|under|for|a|an)\\s+(?:(?:an?|the)\\s+)?[^.?!]{0,20}?\\b" + ab + "s?\\b" +
      "|\\b" + ab + "s?\\s*(?:/|&|,|and)\\s*(?:sc|st|obc)\\b" +
      "|\\b(?:sc|st|obc)\\s*(?:/|&|,|and)\\s*" + ab + "\\b" +
      "|\\b" + ab + "s?\\s+(?:category|caste|students?|candidates?|community|communities|farmers?|girls?|women|youth|families|entrepreneurs?|scholarships?)\\b";
    return new RegExp(re, "i").test(categoryText);
  };
  if (has("pvtg", "particularly vulnerable tribal")) out.caste = "PVTG";
  else if (has("sc", "scheduled castes?|\\bdalits?\\b")) out.caste = "SC";
  else if (has("st", "scheduled tribes?|\\badivasis?\\b")) out.caste = "ST";
  else if (/\bobc\b|other backward class(?:es)?/i.test(categoryText)) out.caste = "OBC";
  else if (/\bdnt\b/i.test(categoryText)) out.caste = "DNT";
  else if (/\bgeneral\s+(?:category|caste)\b/i.test(q)) out.caste = "General";
  else if (/\b(?:muslims?|minority|minorities)\b/i.test(q)) out.caste = "Minority";

  if (/\b(?:bpl|below poverty line)\b/i.test(q)) out.income = "bpl";
  return out;
}

export function normalizeFinderProfile(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const out = {};
  let age = null;
  if (raw.age !== undefined && raw.age !== null && raw.age !== "") age = Number(raw.age);
  else if (typeof raw.date_of_birth === "string") age = ageFromDob(raw.date_of_birth);
  if (age !== null && Number.isFinite(age) && age >= 0 && age <= 120) out.age = Math.floor(age);
  if (typeof raw.state === "string") {
    const state = SCHEME_STATES.find((s) => s.toLowerCase() === raw.state.trim().toLowerCase());
    if (state) out.state = state;
  }
  const g = String(raw.gender || "").toLowerCase();
  if (["woman", "female"].includes(g)) out.gender = "woman";
  else if (["man", "male"].includes(g)) out.gender = "man";
  else if (["another_gender", "transgender"].includes(g)) out.gender = "another_gender";
  return out;
}

// Details stated in the question take precedence over the saved profile.
export function mergeSchemeFilters(question, profile = {}, previous = {}) {
  const merged = { ...normalizeFinderProfile(profile), ...previous, ...extractSchemeFilters(question) };
  const intent = classifySchemeIntent(question);
  const topics = SCHEME_TOPICS.filter((t) => t.re.test(String(question || "")));
  return {
    age: merged.age ?? "",
    state: merged.state || "",
    gender: merged.gender || "",
    status: merged.status || "",
    caste: merged.caste || "",
    disability: merged.disability || "no",
    income: merged.income || "",
    widow: Boolean(merged.widow),
    level: merged.state ? "" : "Central",
    q: intent.kind === "support" ? "" : topics.length === 1 ? topics[0].q : "",
  };
}

export function isSchemeFollowUp(question, memory = []) {
  if (!memory.length || classifySchemeIntent(question).triggered) return false;
  if (!/^(?:and\s+)?(?:what|how) about\b|^(?:and|also)\s+(?:in|for|if)\b/i.test(String(question).trim())) return false;
  if (/\b(?:theft|fir|divorce|police|stolen)\b/i.test(question)) return false;
  const previous = memory.at(-1)?.question || "";
  return classifySchemeIntent(previous).kind === "direct" && Object.keys(extractSchemeFilters(question)).length > 0;
}
