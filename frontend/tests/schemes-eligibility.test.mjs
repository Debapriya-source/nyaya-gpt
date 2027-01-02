import test from "node:test";
import assert from "node:assert/strict";
import {
  parseMySchemeHit,
  parseAgeMap,
  extractIncomeCapLakhs,
  normalizeStateName,
  buildCatalog,
} from "../src/lib/scheme-ingest.mjs";
import {
  normalizeProfile,
  evaluateScheme,
  searchSchemes,
  ageFromDob,
} from "../src/lib/scheme-eligibility.mjs";
import catalog from "../src/lib/schemes_catalog.json" with { type: "json" };

test("ingest parser normalizes myScheme hit fields, states, age maps and income caps", () => {
  assert.equal(
    normalizeStateName("Dadra & Nagar Haveli and Daman & Diu"),
    "Dadra and Nagar Haveli and Daman and Diu",
  );
  assert.equal(extractIncomeCapLakhs("Annual family income up to ₹2.5 lakh per annum."), 2.5);
  assert.equal(extractIncomeCapLakhs("Household income below Rs. 3,00,000/-"), 3);
  assert.equal(extractIncomeCapLakhs("No income cap mentioned here."), null);

  const { age, ageBy } = parseAgeMap({
    general: { gte: 18, lte: 40 },
    sc: { gte: 18, lte: 45 },
    female: { gte: 18, lte: 40 },
  });
  assert.deepEqual(age, [18, 40]);
  assert.deepEqual(ageBy, { sc: [18, 45] });

  const parsed = parseMySchemeHit({
    fields: {
      slug: "yuvasree",
      schemeName: "Yuvasree",
      level: "State",
      beneficiaryState: ["West Bengal"],
      nodalDepartmentName: "Labour Department",
      schemeCategory: ["Skills & Employment"],
      tags: ["Unemployed", "Allowance"],
      briefDescription: "Unemployment assistance of Rs 1500 per month for youth.",
      age: { general: { gte: 18, lte: 45 } },
    },
  });
  assert.equal(parsed.id, "yuvasree");
  assert.equal(parsed.url, "https://www.myscheme.gov.in/schemes/yuvasree");
  assert.deepEqual(parsed.age, [18, 45]);
  assert.equal(parseMySchemeHit({ fields: { schemeName: "No slug" } }), null);
});

test("buildCatalog deduplicates and counts central vs state coverage", () => {
  const built = buildCatalog([
    { id: "a", name: "Alpha", level: "Central", states: ["All"], categories: ["Health & Wellness"], desc: "", url: "https://www.myscheme.gov.in/schemes/a" },
    { id: "a", name: "Alpha Dup", level: "Central", states: ["All"], categories: ["Health & Wellness"], desc: "", url: "https://www.myscheme.gov.in/schemes/a" },
    { id: "b", name: "Beta", level: "State", states: ["West Bengal"], categories: ["Skills & Employment"], desc: "", url: "https://www.myscheme.gov.in/schemes/b" },
  ]);
  assert.equal(built.total, 2);
  assert.equal(built.central, 1);
  assert.equal(built.state, 1);
  assert.equal(built.stateCounts["West Bengal"], 1);
});

test("ageFromDob computes exact age across birthday boundary", () => {
  assert.equal(ageFromDob("2001-06-15", new Date("2027-01-02T00:00:00")), 25);
  assert.equal(ageFromDob("2001-01-02", new Date("2027-01-02T00:00:00")), 26);
  assert.equal(ageFromDob("not-a-date"), null);
});

test("eligibility filter enforces state, age, gender, disability, caste and income rules", () => {
  const sample = {
    id: "wb-women-sc",
    name: "WB Women SC Grant",
    level: "State",
    states: ["West Bengal"],
    categories: ["Women and Child"],
    desc: "Grant for women",
    url: "https://www.myscheme.gov.in/schemes/wb-women-sc",
    age: [18, 40],
    ageBy: { sc: [18, 45] },
    gender: ["Female"],
    caste: ["Scheduled Caste (SC)"],
    bpl: true,
  };
  // Wrong state excluded
  assert.equal(evaluateScheme(sample, normalizeProfile({ state: "Gujarat", age: 25, gender: "woman", caste: "SC" })), null);
  // Wrong gender excluded
  assert.equal(evaluateScheme(sample, normalizeProfile({ state: "West Bengal", age: 25, gender: "man", caste: "SC" })), null);
  // High income excluded for BPL scheme
  assert.equal(evaluateScheme(sample, normalizeProfile({ state: "West Bengal", age: 25, gender: "woman", caste: "SC", income: "above_8" })), null);
  // SC age relaxation allows 43 even though general max is 40
  const ok = evaluateScheme(sample, normalizeProfile({ state: "West Bengal", age: 43, gender: "woman", caste: "SC", income: "bpl" }));
  assert.ok(ok);
  assert.ok(ok.reasons.some((r) => r.includes("West Bengal")));
  assert.ok(ok.reasons.some((r) => r.includes("women")));
});

test("live ingested catalog covers central + all states and returns West Bengal unemployed schemes", () => {
  assert.ok(catalog.total >= 4000, `expected >=4000 schemes, got ${catalog.total}`);
  assert.ok(catalog.central >= 500);
  assert.ok(Object.keys(catalog.stateCounts).length >= 34);

  const wb = searchSchemes(catalog, { state: "West Bengal", age: 25, status: "unemployed" }, { limit: 30 });
  assert.ok(wb.stateCount > 20, "should include West Bengal state schemes");
  assert.ok(wb.centralCount > 100, "should include Central schemes");
  const names = wb.schemes.map((s) => s.name);
  assert.ok(names.includes("Yuvasree"), `expected Yuvasree in top 30, got: ${names.slice(0, 10).join(", ")}`);
  assert.ok(wb.schemes.every((s) => s.url.startsWith("https://www.myscheme.gov.in/schemes/")));
  assert.ok(wb.schemes.every((s) => Array.isArray(s.reasons) && s.reasons.length > 0));

  // Another state: Gujarat farmer
  const gj = searchSchemes(catalog, { state: "Gujarat", age: 35, status: "farmer" }, { limit: 20 });
  assert.ok(gj.stateCount > 50);
  assert.ok(gj.schemes.some((s) => s.states.includes("Gujarat")));
  assert.ok(gj.schemes.every((s) => s.level === "Central" || s.states.includes("Gujarat")));

  // Category filter works
  const cat = searchSchemes(catalog, { state: "West Bengal", age: 25, status: "unemployed", category: "Skills & Employment" });
  assert.ok(cat.total > 0);
  assert.ok(cat.schemes.every((s) => s.categories.includes("Skills & Employment")));
});
