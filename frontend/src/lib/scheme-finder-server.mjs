// Server-only scheme finder for the Ask chat.
import catalog from "./schemes_catalog.json" with { type: "json" };
import { evaluateScheme, normalizeProfile } from "./scheme-eligibility.mjs";
import { eligibilityHints } from "./scheme-context.mjs";
import { officialSchemeUrl } from "./scheme-chat.mjs";
import { redactPII } from "./redact.mjs";
import { supabasePublicConfig, verifySupabaseUser } from "./supabase-server.mjs";
import {
  SCHEME_TOPICS,
  classifySchemeIntent,
  extractSchemeFilters,
  isSchemeFollowUp,
  mergeSchemeFilters,
  normalizeFinderProfile,
  supportRule,
} from "./scheme-finder.mjs";

const WELL_KNOWN = new Set([
  "pm-kisan", "pmfby", "pmay-g", "pmay-u", "pmjjby", "pmsby", "apy", "pmmvy",
  "pmmy", "pmkmdy", "pm-sym", "nsap-ignoaps", "ignwps", "igndps", "pm-gkay",
  "pmjdy", "pmuy2", "pmvs", "csss-cus", "pmkvy-stt", "pm-daksh", "whl-181",
]);

const STATUS_TERMS = {
  farmer: /farm|agricultur|kisan|crop/i,
  student: /student|scholarship|education|fellowship/i,
  unemployed: /unemploy|job|employment|skill|rozgar/i,
  self_employed: /entrepreneur|self.employ|business|loan|artisan|vendor/i,
  retired: /pension|senior citizen|old age|elderly/i,
};

function clip(text, max) {
  const s = String(text || "").replace(/\s+/g, " ").trim();
  if (s.length <= max) return s;
  const cut = s.lastIndexOf(" ", max);
  return s.slice(0, cut > max / 2 ? cut : max).replace(/[,;:\s]+$/, "") + "…";
}

function clean(text, max) {
  return clip(redactPII(String(text || "")).text, max);
}

export async function loadFinderProfile(token) {
  if (!token) return {};
  try {
    const id = await verifySupabaseUser(token);
    if (!id) return {};
    const { url, key } = supabasePublicConfig();
    const res = await fetch(
      url + "/rest/v1/profiles?select=date_of_birth,gender,state&id=eq." + encodeURIComponent(id),
      {
        headers: { apikey: key, Authorization: "Bearer " + token },
        cache: "no-store",
        signal: AbortSignal.timeout(3000),
      },
    );
    if (!res.ok) return {};
    const rows = await res.json();
    return normalizeFinderProfile(Array.isArray(rows) ? rows[0] : null);
  } catch {
    return {};
  }
}

function summary(s) {
  const hints = eligibilityHints(s);
  const level = s.level === "State" && !(s.states || []).includes("All")
    ? "State — " + (s.states || []).slice(0, 3).join(", ")
    : "Central";
  return {
    id: String(s.id),
    name: clean(s.name, 140),
    level,
    benefit: clean(s.desc || (s.benefit || []).join(", "), 220),
    eligibility: clean(
      hints.length ? hints.join("; ") : (s.tags || []).slice(0, 5).join(", ") || "See the official scheme page.",
      220,
    ),
    url: officialSchemeUrl(s.id),
  };
}

export function finderIntent(question, memory = []) {
  const intent = classifySchemeIntent(redactPII(String(question || "")).text);
  if (intent.triggered) return intent;
  if (isSchemeFollowUp(redactPII(String(question || "")).text, memory))
    return { ...classifySchemeIntent(memory.at(-1).question), followUp: true };
  return intent;
}

export function findSchemeMatches(question, { profile = {}, memory = [] } = {}, data = catalog) {
  const safeQuestion = redactPII(String(question || "")).text;
  const intent = finderIntent(safeQuestion, memory);
  if (!intent.triggered) return null;
  const previous = intent.followUp ? redactPII(memory.at(-1).question).text : "";
  const matchQuestion = intent.followUp ? previous : safeQuestion;
  const filters = mergeSchemeFilters(
    safeQuestion,
    profile,
    intent.followUp ? extractSchemeFilters(previous) : {},
  );
  const topics = SCHEME_TOPICS.filter((t) => t.re.test(matchQuestion));
  if (intent.followUp && filters.q === "" && topics.length === 1) filters.q = topics[0].q;
  const normalized = normalizeProfile(filters);
  const support = supportRule(intent.support);
  const topicPatterns = topics.map((t) => new RegExp(t.terms, "i"));
  const lower = matchQuestion.toLowerCase();

  const ranked = [];
  for (const s of data.schemes || []) {
    const isCentral = s.level === "Central" || (s.states || []).includes("All");
    if (!filters.state && !isCentral) continue;
    const base = evaluateScheme(s, normalized);
    if (!base) continue;
    const text = [s.name, s.short || "", ...(s.tags || []), s.desc || ""].join(" ");
    const title = s.name + " " + (s.short || "");
    let score = base.score;

    if (support) {
      const relevant = support.ids.includes(s.id) || support.match.test(text);
      if (!relevant) continue;
      if (support.ids.includes(s.id)) score += 200;
      else score += 40;
    }
    if (topicPatterns.length) {
      let hit = false;
      for (const p of topicPatterns) {
        if (p.test(title)) { score += 70; hit = true; }
        else if (p.test(text)) { score += 35; hit = true; }
      }
      if (!hit) score -= 60;
    }
    if (filters.status && STATUS_TERMS[filters.status]?.test(title)) score += 30;
    if (filters.widow) {
      if (/widow/i.test(text) || s.marital?.includes("Widowed")) score += 100;
    } else if (s.marital?.length && s.marital.every((m) => m === "Widowed")) {
      score -= 45;
    }
    if (!filters.caste && (s.caste?.length || s.minority)) score -= 18;
    if (!filters.gender && s.gender?.length === 1) score -= 5;
    if (filters.caste && s.name && new RegExp("\\b" + filters.caste + "\\b", "i").test(s.name)) score += 10;

    // Avoid highly specific schemes unless the user mentioned that group.
    if (s.occupation?.length && !s.occupation.includes("Farmer") && !s.occupation.includes("Student")) {
      const mentioned = s.occupation.some((o) =>
        o.toLowerCase().split(/[^a-z]+/).some((w) => w.length > 4 && lower.includes(w.slice(0, 5))),
      );
      if (!mentioned) score -= 25;
    }
    // Penalize schemes restricted to groups the user did not mention.
    const restrictedGroups = [
      [/\bpolice\b|home guards|paramilitary/i, /police|home guard|paramilitary/i],
      [/ex[ -]?servicemen|ex[ -]?service personnel|armed forces|war veterans|soldiers|military/i, /servicemen|army|armed forces|veteran|soldier|military/i],
      [/transport workers|bus workers/i, /transport|driver|bus/i],
      [/safai karamchari|sanitary workers|manual scavengers/i, /safai|sanitation|sanitary|scavenger/i],
      [/government employees|state employees|civil servants/i, /government employee|state employee|civil servant/i],
      [/sports?persons?|sportspersons|athletes/i, /sport|athlete|player/i],
      [/journalists?|advocates?|lawyers?/i, /journalist|advocate|lawyer/i],
      [/weavers?|handloom|artisans?|fisherm[ae]n|fisheries|fish farmers/i, /weav|handloom|artisan|fish/i],
      [/prisoners?|orphans?|deceased employees/i, /prison|orphan|deceased|died|death/i],
      [/overseas|abroad/i, /overseas|abroad/i],
    ];
    const scope = s.name + " " + (s.desc || "");
    for (const [group, mentioned] of restrictedGroups) {
      if (group.test(scope) && !mentioned.test(matchQuestion)) score -= group.test(s.name) ? 65 : 45;
    }
    if (!support && s.id === "whl-181") score -= 70;
    if (filters.status && s.occupation?.length) {
      if (filters.status !== "farmer" && s.occupation.includes("Farmer")) score -= 15;
    }
    if (!filters.status) {
      if ((filters.age === "" || filters.age < 55) && s.name && /senior citizen|old age/i.test(s.name)) score -= 20;
      if (s.student && filters.age !== "" && filters.age > 30) score -= 25;
    }
    if (/award|fellowship for research|study tour|training program for/i.test(s.name)) score -= 20;
    if (WELL_KNOWN.has(s.id)) score += 45;
    else if (/^pradhan mantri\b/i.test(s.name)) score += 12;
    if (s.short && s.short.length >= 4 && lower.includes(String(s.short).toLowerCase())) score += 120;
    if (lower.includes(String(s.name).toLowerCase())) score += 150;
    if (filters.state && s.states?.includes(filters.state)) score += 5;
    ranked.push({ s, score });
  }
  ranked.sort((a, b) => b.score - a.score || a.s.name.localeCompare(b.s.name));

  let selected;
  if (support) {
    selected = ranked.slice(0, intent.kind === "support" ? 5 : 6);
  } else {
    // Prefer a varied mix: do not fill the whole card with near-duplicate schemes.
    selected = [];
    if (filters.state) {
      const state = ranked.filter((r) => r.s.level === "State").slice(0, 3);
      const central = ranked.filter((r) => r.s.level !== "State").slice(0, 6 - state.length);
      selected = [...state, ...central].sort((a, b) => b.score - a.score);
      if (selected.length < 6) {
        for (const r of ranked) {
          if (!selected.includes(r)) selected.push(r);
          if (selected.length >= 6) break;
        }
      }
    } else {
      selected = ranked.slice(0, 6);
    }
  }

  return {
    kind: intent.kind,
    support: intent.support || null,
    filters,
    needsState: !filters.state,
    schemes: selected.map(({ s }) => summary(s)),
  };
}

export const STATE_NUDGE =
  "No state was provided, so only central schemes are shown. Tell me your state to see state schemes too.";

export function schemeFinderContext(result) {
  if (!result?.schemes?.length) return "";
  const f = result.filters;
  const details = [
    f.age !== "" && f.age !== undefined ? "age " + f.age : "",
    f.state ? "state " + f.state : "",
    f.gender ? "gender " + f.gender.replace("another_gender", "another gender") : "",
    f.status ? "occupation or status " + f.status.replaceAll("_", " ") : "",
    f.caste ? "social category " + f.caste : "",
    f.disability === "yes" ? "person with disability" : "",
    f.widow ? "widow" : "",
    f.income === "bpl" ? "below poverty line" : "",
  ].filter(Boolean);
  const entries = result.schemes.map((s, i) =>
    [
      (i + 1) + ". Name: " + redactPII(s.name).text,
      "Level: " + redactPII(s.level).text,
      "Benefit: " + redactPII(s.benefit).text,
      "Eligibility: " + redactPII(s.eligibility).text,
      "Official page: " + officialSchemeUrl(s.id),
    ].join("\n"),
  );
  return (
    "\n\nGovernment schemes found in the local catalog (supplied separately from the legal texts):\n" +
    "Instruction: Briefly mention the schemes below that are relevant to the user's question, presenting them as schemes the user may qualify for. " +
    "Never invent eligibility rules, benefits, amounts or schemes. If a detail is not listed, say that the user should check the official scheme page. " +
    "Do not state that the user is definitely eligible. Use only the scheme links provided here. " +
    "Use short paragraphs or a simple bulleted list. Do not use tables. " +
    "The interface displays official links under your answer, so keep the description of each scheme to one sentence. " +
    (result.kind === "support"
      ? "Answer the main legal question first, then add a brief mention of relevant support. "
      : "Government welfare schemes are an allowed topic: explain the relevant schemes below even if the legal texts do not cover them. ") +
    (result.needsState ? STATE_NUDGE + " " : "") +
    (details.length ? "\nUser details for matching: " + redactPII(details.join("; ")).text : "") +
    "\n" + entries.join("\n\n")
  );
}
