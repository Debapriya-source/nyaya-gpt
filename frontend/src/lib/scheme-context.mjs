// Server-only helpers for "Ask about this" scheme chats: validate the scheme
// reference a client sends and build the scheme context from the server's own
// catalog (never from client text).
import catalog from "./schemes_catalog.json" with { type: "json" };
import { normalizeSchemeProfile, officialSchemeUrl } from "./scheme-chat.mjs";

export { officialSchemeUrl };

export const MAX_SCHEME_CONTEXT_CHARS = 4000;
const MAX_SCHEME_PAYLOAD_CHARS = 1500;
const ID_RE = /^[a-z0-9][a-z0-9._-]{0,119}$/i;

const byId = new Map((catalog.schemes || []).map((s) => [String(s.id).toLowerCase(), s]));

export function findScheme(id) {
  if (typeof id !== "string" || !ID_RE.test(id)) return null;
  return byId.get(id.toLowerCase()) || null;
}

// Validates the "scheme" field of a chat request. Returns
// { scheme, profile } or { error } when the field is present but invalid.
export function parseSchemeRequest(raw) {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== "object" || Array.isArray(raw)) return { error: "invalid" };
  let size = 0;
  try {
    size = JSON.stringify(raw).length;
  } catch {
    return { error: "invalid" };
  }
  if (size > MAX_SCHEME_PAYLOAD_CHARS) return { error: "too-large" };
  const scheme = findScheme(raw.id);
  if (!scheme) return { error: "unknown" };
  return { scheme, profile: normalizeSchemeProfile(raw.profile) };
}

const list = (v) => (Array.isArray(v) ? v.filter(Boolean).join(", ") : v ? String(v) : "");

// Eligibility hints stored in the catalog, written as plain sentences.
export function eligibilityHints(s) {
  const hints = [];
  if (Array.isArray(s.age) && (s.age[0] > 0 || s.age[1] < 99))
    hints.push("Age: " + s.age[0] + " to " + (s.age[1] >= 99 ? "any" : s.age[1]) + " years");
  if (s.ageBy && typeof s.ageBy === "object") {
    const parts = Object.entries(s.ageBy)
      .filter(([, v]) => Array.isArray(v))
      .map(([k, v]) => k + ": " + v[0] + " to " + v[1]);
    if (parts.length) hints.push("Age varies by group: " + parts.join("; "));
  }
  if (s.gender) hints.push("Gender: " + list(s.gender));
  if (s.caste) hints.push("Social category: " + list(s.caste));
  if (s.residence) hints.push("Residence: " + list(s.residence));
  if (s.employment) hints.push("Employment: " + list(s.employment));
  if (s.occupation) hints.push("Occupation: " + list(s.occupation));
  if (s.student) hints.push("Student: " + list(s.student));
  if (s.disability) hints.push("Disability: " + list(s.disability));
  if (s.marital) hints.push("Marital status: " + list(s.marital));
  if (s.minority) hints.push("Minority: " + list(s.minority));
  if (s.bpl) hints.push("BPL: " + list(s.bpl));
  if (s.maxIncome) hints.push("Maximum annual family income: ₹" + Number(s.maxIncome).toLocaleString("en-IN"));
  return hints;
}

export function schemeContextText(s) {
  const lines = [];
  lines.push("Scheme name: " + s.name + (s.short && s.short !== s.name ? " (" + s.short + ")" : ""));
  lines.push("Level: " + (s.level === "State" ? "State government scheme" : "Central government scheme"));
  if (s.level === "State" && s.states?.length) lines.push("State / UT: " + list(s.states));
  if (s.ministry) lines.push("Ministry / department: " + s.ministry);
  if (s.categories?.length) lines.push("Categories: " + list(s.categories));
  if (s.desc) lines.push("Description: " + s.desc);
  if (s.benefit?.length) lines.push("Benefit type: " + list(s.benefit));
  const hints = eligibilityHints(s);
  lines.push(
    hints.length
      ? "Eligibility details listed in the scheme data:\n- " + hints.join("\n- ")
      : "Eligibility details listed in the scheme data: none beyond the description.",
  );
  lines.push("Required documents: not listed in the scheme data.");
  lines.push("Application steps: not listed in the scheme data.");
  lines.push("Official scheme page: " + officialSchemeUrl(s.id));
  const text = lines.join("\n");
  return text.length > MAX_SCHEME_CONTEXT_CHARS ? text.slice(0, MAX_SCHEME_CONTEXT_CHARS) + " …" : text;
}

const GENDER_LABELS = { woman: "Woman", man: "Man", another_gender: "Another gender" };

export function profileContextText(profile) {
  const parts = [];
  if (profile?.age !== undefined) parts.push("age " + profile.age);
  if (profile?.state) parts.push("state " + profile.state);
  if (profile?.gender) parts.push("gender " + GENDER_LABELS[profile.gender]);
  return parts.length ? "User details shared for eligibility guidance: " + parts.join("; ") + "." : "";
}
