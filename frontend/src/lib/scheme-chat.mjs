// "Ask about this" scheme chats: client-safe helpers (no catalog import, so the
// 3.5 MB scheme catalog stays on the server). Server helpers: scheme-context.mjs.

export const SCHEME_QUESTIONS = ["Am I eligible?", "What documents do I need?", "How do I apply?"];

const GENDERS = { woman: "Woman", man: "Man", another_gender: "Another gender" };

export function officialSchemeUrl(id) {
  return "https://www.myscheme.gov.in/schemes/" + encodeURIComponent(String(id));
}

// Keeps only age, state and gender, each strictly validated.
export function normalizeSchemeProfile(raw) {
  const out = {};
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return out;
  const age = Number(raw.age);
  if (raw.age !== "" && raw.age !== null && raw.age !== undefined && Number.isFinite(age) && age >= 0 && age <= 120)
    out.age = Math.floor(age);
  if (typeof raw.state === "string") {
    const state = raw.state.trim().slice(0, 60);
    if (state && /^[\p{L} .&()-]+$/u.test(state)) out.state = state;
  }
  if (typeof raw.gender === "string" && GENDERS[raw.gender]) out.gender = raw.gender;
  return out;
}

// Questions the catalog alone usually cannot answer (documents, how to apply,
// status, deadlines), so an official government web search is worthwhile.
export function schemeNeedsOfficialSearch(question) {
  return /\b(documents?|apply|application|applying|register|registration|deadline|last date|status|track|office|portal|forms?|certificates?|how (?:do|can|to)|where (?:do|can|to)|procedure|process|steps?|renew|helpline|contact)\b/i.test(
    String(question || ""),
  );
}

export function schemeSearchQuery(scheme, question) {
  const where = scheme.level === "State" && scheme.states?.length ? " " + scheme.states[0] : "";
  return (scheme.name + where + " scheme " + String(question || "")).slice(0, 300);
}

// Client-side record for a new scheme chat (stored like any other chat/matter).
export function schemeChatRecord(scheme, profile, id) {
  const name = String(scheme.name || "Government scheme").slice(0, 100);
  return {
    id,
    question: name,
    title: name,
    renamed: true,
    key: "schemes",
    steps: [],
    checks: [],
    notes: "",
    closed: false,
    turns: [],
    scheme: {
      id: scheme.id,
      name,
      url: officialSchemeUrl(scheme.id),
      profile: normalizeSchemeProfile(profile),
    },
  };
}
