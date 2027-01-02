import { normalizeStateName } from "./scheme-ingest.mjs";

export const STATUS_OPTIONS = [
  ["", "Any / Prefer not to say"],
  ["unemployed", "Unemployed / Job seeker"],
  ["student", "Student"],
  ["employed", "Employed (salaried / worker)"],
  ["self_employed", "Self-employed / Entrepreneur"],
  ["farmer", "Farmer / Agriculture"],
  ["retired", "Retired / Senior citizen"],
];

export const INCOME_OPTIONS = [
  ["", "Any / Prefer not to say"],
  ["bpl", "BPL / Under ₹1 lakh"],
  ["under_2.5", "₹1 lakh – ₹2.5 lakh"],
  ["2.5_to_5", "₹2.5 lakh – ₹5 lakh"],
  ["5_to_8", "₹5 lakh – ₹8 lakh"],
  ["above_8", "Above ₹8 lakh"],
];

export const CASTE_OPTIONS = [
  ["", "Any / Prefer not to say"],
  ["General", "General"],
  ["OBC", "OBC"],
  ["SC", "Scheduled Caste (SC)"],
  ["ST", "Scheduled Tribe (ST)"],
  ["Minority", "Minority"],
  ["PVTG", "PVTG"],
  ["DNT", "DNT / Nomadic"],
];

const GENDER_MAP = {
  woman: "Female",
  female: "Female",
  man: "Male",
  male: "Male",
  another_gender: "Transgender",
  transgender: "Transgender",
};

const CASTE_MAP = {
  general: "General",
  obc: "Other Backward Class (OBC)",
  "other backward class (obc)": "Other Backward Class (OBC)",
  sc: "Scheduled Caste (SC)",
  "scheduled caste (sc)": "Scheduled Caste (SC)",
  st: "Scheduled Tribe (ST)",
  "scheduled tribe (st)": "Scheduled Tribe (ST)",
  pvtg: "Particularly Vulnerable Tribal Group (PVTG)",
  dnt: "De-Notified, Nomadic, and Semi-Nomadic (DNT) communities",
  minority: "Minority",
};

const INCOME_MIN_LAKHS = {
  bpl: 0,
  "under_2.5": 1,
  "2.5_to_5": 2.5,
  "5_to_8": 5,
  above_8: 8,
};

export function ageFromDob(dobStr, now = new Date()) {
  if (!dobStr) return null;
  const dob = new Date(String(dobStr).trim() + "T00:00:00");
  if (Number.isNaN(dob.getTime())) return null;
  let age = now.getFullYear() - dob.getFullYear();
  if (
    now.getMonth() < dob.getMonth() ||
    (now.getMonth() === dob.getMonth() && now.getDate() < dob.getDate())
  ) {
    age--;
  }
  return age >= 0 && age <= 120 ? age : null;
}

export function normalizeProfile(raw = {}) {
  let age = null;
  if (raw.age !== undefined && raw.age !== null && String(raw.age).trim() !== "") {
    const n = Number(raw.age);
    if (Number.isFinite(n) && n >= 0 && n <= 120) age = Math.floor(n);
  } else if (raw.dob || raw.date_of_birth) {
    age = ageFromDob(raw.dob || raw.date_of_birth);
  }

  const state = normalizeStateName(raw.state || "");
  const genderRaw = String(raw.gender || "").trim().toLowerCase();
  const gender = GENDER_MAP[genderRaw] || "";
  const status = String(raw.status || "").trim().toLowerCase();
  const income = String(raw.income || "").trim().toLowerCase();
  const casteRaw = String(raw.caste || "").trim().toLowerCase();
  const caste = CASTE_MAP[casteRaw] || "";
  const disabilityRaw = String(raw.disability || "").trim().toLowerCase();
  const disability =
    disabilityRaw === "yes" || disabilityRaw === "true"
      ? "yes"
      : disabilityRaw === "no" || disabilityRaw === "false"
        ? "no"
        : "";
  const category = String(raw.category || "").trim();
  const level = String(raw.level || "").trim();
  const q = String(raw.q || "").trim();

  return { age, state, gender, status, income, caste, disability, category, level, q };
}

function effectiveAgeRange(scheme, profile) {
  if (!scheme.age) return null;
  if (scheme.ageBy) {
    if (profile.disability === "yes" && scheme.ageBy["person with disability"]) {
      return scheme.ageBy["person with disability"];
    }
    const casteKey = {
      "Scheduled Caste (SC)": "sc",
      "Scheduled Tribe (ST)": "st",
      "Other Backward Class (OBC)": "obc",
    }[profile.caste];
    if (casteKey && scheme.ageBy[casteKey]) return scheme.ageBy[casteKey];
    const genderKey = profile.gender ? profile.gender.toLowerCase() : "";
    if (genderKey && scheme.ageBy[genderKey]) return scheme.ageBy[genderKey];
  }
  return scheme.age;
}

const normWord = (s) =>
  String(s || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();

export function evaluateScheme(scheme, profile) {
  const reasons = [];
  let score = 0;

  // 1. State / Level filter
  const states = scheme.states || [];
  const isCentral = scheme.level === "Central" || states.includes("All");
  const matchesState = Boolean(profile.state && states.includes(profile.state));

  if (profile.level === "Central" && !isCentral) return null;
  if (profile.level === "State" && scheme.level !== "State") return null;

  if (profile.state) {
    if (!isCentral && !matchesState) return null;
    if (matchesState) {
      score += 20;
      reasons.push(`${profile.state} state scheme`);
    } else {
      score += 5;
      reasons.push("Central scheme (All India)");
    }
  } else {
    reasons.push(isCentral ? "Central scheme" : `${states[0] || "State"} scheme`);
  }

  // 2. Age filter
  if (profile.age !== null) {
    const range = effectiveAgeRange(scheme, profile);
    if (range) {
      const [min, max] = range;
      if (profile.age < min || profile.age > max) return null;
      if (min > 0 || max < 99) {
        score += max - min <= 45 ? 10 : 4;
        reasons.push(`Fits age ${profile.age} (${min}–${max})`);
      }
    }
  }

  // 3. Gender filter
  if (scheme.gender?.length) {
    if (profile.gender && !scheme.gender.includes(profile.gender)) return null;
    if (profile.gender && scheme.gender.includes(profile.gender)) {
      score += 15;
      reasons.push(
        profile.gender === "Female"
          ? "For women"
          : profile.gender === "Male"
            ? "For men"
            : "For transgender applicants",
      );
    }
  }

  // 4. Disability filter
  if (scheme.disability) {
    if (profile.disability === "no") return null;
    if (profile.disability === "yes") {
      score += 25;
      reasons.push("For persons with disabilities");
    }
  }

  // 5. Caste / Minority filter
  if (scheme.caste?.length) {
    if (profile.caste && profile.caste !== "Minority" && !scheme.caste.includes(profile.caste)) {
      return null;
    }
    if (profile.caste && scheme.caste.includes(profile.caste)) {
      score += 18;
      reasons.push(`For ${profile.caste}`);
    }
  }
  if (scheme.minority) {
    if (profile.caste && profile.caste !== "Minority") return null;
    if (profile.caste === "Minority") {
      score += 22;
      reasons.push("For minority communities");
    }
  }

  // 6. Income / BPL filter
  if (profile.income) {
    const minLakhs = INCOME_MIN_LAKHS[profile.income] ?? 0;
    if (scheme.bpl && minLakhs >= 2.5) return null;
    if (scheme.maxIncome != null && minLakhs > scheme.maxIncome) return null;
    if (profile.income === "bpl" && scheme.bpl) {
      score += 20;
      reasons.push("For BPL / low-income households");
    } else if (scheme.maxIncome != null && minLakhs <= scheme.maxIncome) {
      score += 8;
      reasons.push(`Income limit up to ₹${scheme.maxIncome}L`);
    }
  }

  // 7. Occupation / Employment status filter & scoring
  const emp = scheme.employment || [];
  const occ = scheme.occupation || [];
  const cats = scheme.categories || [];
  const textBlob = (scheme.name + " " + (scheme.tags || []).join(" ") + " " + scheme.desc).toLowerCase();

  if (profile.status) {
    if (profile.status === "unemployed") {
      if (emp.length && !emp.includes("Unemployed")) return null;
      if (scheme.student && !emp.includes("Unemployed")) return null;
      if (emp.includes("Unemployed")) {
        score += 38;
        reasons.push("For unemployed applicants");
      } else if (
        cats.includes("Skills & Employment") ||
        /\bunemploy|job\s*seek|yuvasree|yuvashree|bharsha|stipend|apprentice|skill\s*train/i.test(textBlob)
      ) {
        score += 18;
        reasons.push("Skills & employment support");
      }
    } else if (profile.status === "student") {
      if (emp.length && !emp.includes("Unemployed") && !scheme.student) return null;
      if (scheme.student || occ.includes("Student")) {
        score += 38;
        reasons.push("For students");
      } else if (cats.includes("Education & Learning") || /scholarship|student|fellowship|tuition/i.test(textBlob)) {
        score += 16;
        reasons.push("Education & scholarship");
      }
    } else if (profile.status === "farmer") {
      if (scheme.student) return null;
      if (occ.includes("Farmer") || occ.includes("Dairy Farmer")) {
        score += 38;
        reasons.push("For farmers");
      } else if (cats.includes("Agriculture,Rural & Environment")) {
        score += 16;
        reasons.push("Agriculture & rural support");
      }
    } else if (profile.status === "employed") {
      if (emp.length && !emp.includes("Employed")) return null;
      if (scheme.student) return null;
      if (emp.includes("Employed")) {
        score += 28;
        reasons.push("For employed workers");
      }
    } else if (profile.status === "self_employed") {
      if (emp.length && !emp.includes("Self-Employed/ Entrepreneur")) return null;
      if (scheme.student) return null;
      if (emp.includes("Self-Employed/ Entrepreneur")) {
        score += 35;
        reasons.push("For self-employed & entrepreneurs");
      } else if (cats.includes("Business & Entrepreneurship")) {
        score += 16;
        reasons.push("Business & entrepreneurship");
      }
    } else if (profile.status === "retired") {
      if (scheme.student) return null;
      if (emp.length && emp.includes("Unemployed") && emp.length === 1) return null;
      if (/pension|senior\s*citizen|old\s*age|retired|elderly/i.test(textBlob)) {
        score += 30;
        reasons.push("Pension & senior citizen support");
      }
    }
  }

  // 8. Free-text keyword filter
  if (profile.q) {
    const words = normWord(profile.q).split(" ").filter(Boolean);
    if (words.length) {
      const hay = normWord(
        [
          scheme.name,
          scheme.short || "",
          scheme.ministry || "",
          ...(scheme.states || []),
          ...(scheme.categories || []),
          ...(scheme.tags || []),
          scheme.desc || "",
        ].join(" "),
      );
      const compact = hay.replaceAll(" ", "");
      if (!words.every((w) => hay.includes(w) || compact.includes(w))) return null;
      const titleNorm = normWord(scheme.name + " " + (scheme.short || ""));
      if (words.every((w) => titleNorm.includes(w))) score += 25;
      else score += 10;
      reasons.push(`Matches "${profile.q}"`);
    }
  }

  if (reasons.length < 2 && cats[0]) {
    reasons.push(cats[0]);
  }

  return {
    ...scheme,
    score,
    reasons: reasons.slice(0, 4),
  };
}

export function searchSchemes(catalog, rawProfile = {}, { limit = 24, offset = 0 } = {}) {
  const profile = normalizeProfile(rawProfile);
  const allMatches = [];
  for (const scheme of catalog.schemes || []) {
    const match = evaluateScheme(scheme, profile);
    if (match) allMatches.push(match);
  }

  // Category facet counts BEFORE applying the selected category filter
  const catCounts = new Map();
  let centralCount = 0;
  let stateCount = 0;
  for (const m of allMatches) {
    if (m.level === "Central") centralCount++;
    else stateCount++;
    for (const c of m.categories || []) {
      catCounts.set(c, (catCounts.get(c) || 0) + 1);
    }
  }

  const filtered =
    profile.category && profile.category !== "All"
      ? allMatches.filter((m) => (m.categories || []).includes(profile.category))
      : allMatches;

  filtered.sort((a, b) => b.score - a.score || a.name.localeCompare(b.name));

  const safeOffset = Math.max(0, Number(offset) || 0);
  const safeLimit = Math.min(100, Math.max(1, Number(limit) || 24));
  const page = filtered.slice(safeOffset, safeOffset + safeLimit);

  const categories = [...catCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([name, count]) => ({ name, count }));

  return {
    source: catalog.source,
    captured: catalog.captured,
    catalogTotal: catalog.total,
    total: filtered.length,
    unfilteredTotal: allMatches.length,
    centralCount,
    stateCount,
    categories,
    schemes: page,
    hasMore: safeOffset + page.length < filtered.length,
  };
}
