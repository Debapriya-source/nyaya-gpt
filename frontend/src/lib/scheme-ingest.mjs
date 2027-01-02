export const MYSCHEME_ORIGIN = "https://www.myscheme.gov.in";
export const MYSCHEME_SEARCH_URL =
  "https://www.myscheme.gov.in/api/apisetu/search/schemes";
export const USER_AGENT =
  "NyayaGPT/3.0 (public-scheme-eligibility-index; https://nyayagpt.debapriyadas.com)";

export const FACET_ENRICHMENTS = [
  { field: "gender", identifier: "gender", values: ["Female", "Male", "Transgender"] },
  {
    field: "caste",
    identifier: "caste",
    values: [
      "Scheduled Caste (SC)",
      "Scheduled Tribe (ST)",
      "Other Backward Class (OBC)",
      "General",
      "Particularly Vulnerable Tribal Group (PVTG)",
      "De-Notified, Nomadic, and Semi-Nomadic (DNT) communities",
    ],
  },
  {
    field: "employment",
    identifier: "employmentStatus",
    values: ["Unemployed", "Employed", "Self-Employed/ Entrepreneur"],
  },
  {
    field: "occupation",
    identifier: "occupation",
    values: [
      "Farmer",
      "Construction Worker",
      "Unorganized Worker",
      "Fishermen",
      "Artists",
      "Artisans, Spinners & Weavers",
      "Student",
      "Organized Worker",
      "Sportsperson",
      "Ex Servicemen",
      "Journalist",
      "Dairy Farmer",
      "Safai Karamchari",
      "Teacher / Faculty",
      "Coir Worker",
      "Street Vendor",
      "Health Worker",
      "Khadi Artisan",
      "Lawyer / Law Graduate / Advocate",
    ],
  },
  { field: "residence", identifier: "residence", values: ["Rural", "Urban"] },
  {
    field: "marital",
    identifier: "maritalStatus",
    values: ["Widowed", "Married", "Never Married", "Divorced", "Separated"],
  },
  { field: "student", identifier: "isStudent", values: ["Yes"], boolean: true },
  { field: "disability", identifier: "disability", values: ["Yes"], boolean: true },
  { field: "bpl", identifier: "isBpl", values: ["Yes"], boolean: true },
  { field: "bpl", identifier: "isEconomicDistress", values: ["Yes"], boolean: true },
  { field: "minority", identifier: "minority", values: ["Yes"], boolean: true },
  { field: "benefit", identifier: "benefitTypes", values: ["Cash", "In Kind", "Composite"] },
];

export function cleanText(value, maxLen = 360) {
  const text = String(value || "")
    .replace(/\s+/g, " ")
    .trim();
  if (!text) return "";
  if (text.length <= maxLen) return text;
  const cut = text.lastIndexOf(" ", maxLen);
  return text.slice(0, cut > 120 ? cut : maxLen).trim() + "…";
}

export function normalizeStateName(name) {
  const s = String(name || "").replace(/\s+/g, " ").trim();
  if (!s) return "";
  if (/^dadra\s*(?:&|and)\s*nagar\s*haveli/i.test(s)) {
    return "Dadra and Nagar Haveli and Daman and Diu";
  }
  return s;
}

export function extractIncomeCapLakhs(text) {
  const s = String(text || "");
  if (!s) return null;
  // Match patterns like "up to ₹2.5 lakh", "below Rs. 3,00,000", "not exceed ₹ 1.50 lakhs", "income <= 8 lakh"
  const lakhMatch = s.match(
    /(?:annual|family|household|parental)?\s*income[^.\n]{0,45}?(?:up\s*to|below|less\s*than|not\s*(?:exceed|more\s*than)|<=|≤|under)\s*(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lac)s?/i,
  );
  if (lakhMatch) {
    const val = Number(lakhMatch[1]);
    if (val > 0 && val <= 50) return val;
  }
  const rupeeMatch = s.match(
    /(?:annual|family|household|parental)?\s*income[^.\n]{0,45}?(?:up\s*to|below|less\s*than|not\s*(?:exceed|more\s*than)|<=|≤|under)\s*(?:₹|rs\.?|inr)\s*([\d,]{5,9})(?:\s*\/-)?/i,
  );
  if (rupeeMatch) {
    const num = Number(rupeeMatch[1].replace(/,/g, ""));
    if (num >= 10000 && num <= 5000000) return Math.round((num / 100000) * 100) / 100;
  }
  return null;
}

export function parseAgeMap(ageObj) {
  if (!ageObj || typeof ageObj !== "object") return { age: null, ageBy: null };
  const readRange = (r) => {
    if (!r || typeof r !== "object") return null;
    const min = Number.isFinite(Number(r.gte)) ? Number(r.gte) : null;
    const max = Number.isFinite(Number(r.lte)) ? Number(r.lte) : null;
    if (min === null && max === null) return null;
    return [min ?? 0, max ?? 120];
  };
  const general = readRange(ageObj.general) || readRange(Object.values(ageObj)[0]);
  if (!general) return { age: null, ageBy: null };
  const ageBy = {};
  for (const [k, v] of Object.entries(ageObj)) {
    const range = readRange(v);
    if (!range) continue;
    if (range[0] !== general[0] || range[1] !== general[1]) {
      ageBy[k.toLowerCase()] = range;
    }
  }
  return {
    age: general,
    ageBy: Object.keys(ageBy).length ? ageBy : null,
  };
}

export function parseMySchemeHit(hit) {
  const f = hit?.fields;
  if (!f || !f.slug || !f.schemeName) return null;
  const slug = String(f.slug).trim();
  const level = f.level === "Central" ? "Central" : "State";
  const rawStates = Array.isArray(f.beneficiaryState) ? f.beneficiaryState : [];
  const states = rawStates
    .map(normalizeStateName)
    .filter(Boolean);
  if (!states.length) states.push(level === "Central" ? "All" : "");
  const ministry = cleanText(f.nodalMinistryName || f.nodalDepartmentName || "", 160);
  const categories = Array.isArray(f.schemeCategory)
    ? f.schemeCategory.map((c) => cleanText(c, 80)).filter(Boolean)
    : [];
  const tags = Array.isArray(f.tags)
    ? f.tags.map((t) => cleanText(t, 60)).filter(Boolean)
    : [];
  const desc = cleanText(f.briefDescription, 340);
  const { age, ageBy } = parseAgeMap(f.age);
  const maxIncomeLakhs = extractIncomeCapLakhs(f.briefDescription);

  const scheme = {
    id: slug,
    name: cleanText(f.schemeName, 200),
    level,
    states: states.filter(Boolean),
    categories,
    desc,
    url: `${MYSCHEME_ORIGIN}/schemes/${encodeURIComponent(slug)}`,
  };
  if (f.schemeShortTitle) {
    const short = cleanText(f.schemeShortTitle, 40);
    if (short && short.toLowerCase() !== scheme.name.toLowerCase()) scheme.short = short;
  }
  if (ministry) scheme.ministry = ministry;
  if (tags.length) scheme.tags = tags;
  if (age) scheme.age = age;
  if (ageBy) scheme.ageBy = ageBy;
  if (maxIncomeLakhs !== null) scheme.maxIncome = maxIncomeLakhs;
  return scheme;
}

export function buildCatalog(schemes, captured = new Date().toISOString()) {
  const deduped = new Map();
  for (const s of schemes) {
    if (s && s.id && !deduped.has(s.id)) deduped.set(s.id, s);
  }
  const list = [...deduped.values()].sort((a, b) => a.name.localeCompare(b.name));
  let central = 0;
  let state = 0;
  const stateCounts = {};
  const categoryCounts = {};
  for (const s of list) {
    if (s.level === "Central") central++;
    else state++;
    for (const st of s.states || []) {
      if (st && st !== "All") stateCounts[st] = (stateCounts[st] || 0) + 1;
    }
    for (const cat of s.categories || []) {
      categoryCounts[cat] = (categoryCounts[cat] || 0) + 1;
    }
  }
  const categories = Object.entries(categoryCounts)
    .sort((a, b) => b[1] - a[1])
    .map(([name]) => name);
  return {
    source: MYSCHEME_ORIGIN,
    captured,
    total: list.length,
    central,
    state,
    stateCounts,
    categories,
    schemes: list,
  };
}
