import { prepare } from "./guide.mjs";
import { redactText } from "./redact.mjs";

export const MAX_STEPS = 30;
const AUTO_LIMIT = 12;
const STOP = new Set("a an and the to of for your you in on or with any about is are be if as it this that what when where which".split(" "));

export const normalizeStep = (s) =>
  String(s ?? "").toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, " ").trim();

export function similarSteps(a, b) {
  const x = normalizeStep(a), y = normalizeStep(b);
  if (!x || !y) return false;
  if (x === y) return true;
  const words = (s) => new Set(s.split(" ").filter((w) => !STOP.has(w)));
  const A = words(x), B = words(y);
  if (A.size < 3 || B.size < 3) return false;
  let common = 0;
  for (const w of A) if (B.has(w)) common++;
  return common / (A.size + B.size - common) >= 0.75;
}

function cleanLine(s) {
  if (typeof s !== "string") return "";
  return redactText(s)
    .replace(/\s+/g, " ")
    .replace(/^\s*(?:[-•*]+|\d+[.)])\s+/, "")
    .replace(/\*\*|__|`/g, "")
    .trim();
}

function shorten(s, max) {
  if (s.length <= max) return s;
  const cut = s.slice(0, max - 1);
  return cut.slice(0, Math.max(cut.lastIndexOf(" "), max - 30)).replace(/[\s,;:.-]+$/, "") + "…";
}

// Validates model output; returns null when it cannot be used.
function asLines(value) {
  if (typeof value === "string") return value.split(/\n+/).filter((s) => s.trim());
  if (Array.isArray(value))
    return value.map((v) =>
      v && typeof v === "object" ? (v.text ?? v.step ?? v.description ?? "") : v,
    );
  return value;
}

export function validatePreparation(data) {
  if (data && typeof data === "object")
    data = { ...data, steps: asLines(data.steps ?? data.checklist), summary: asLines(data.summary) };
  if (!data || !Array.isArray(data.steps) || !Array.isArray(data.summary)) return null;
  const steps = [], summary = [];
  for (const raw of data.steps) {
    const s = shorten(cleanLine(raw), 200);
    if (s && !steps.some((x) => similarSteps(x, s))) steps.push(s);
  }
  for (const raw of data.summary) {
    const s = shorten(cleanLine(raw), 300);
    if (s && !summary.some((x) => normalizeStep(x) === normalizeStep(s))) summary.push(s);
  }
  if (steps.length < 3 || summary.length < 2) return null;
  const result = { steps: steps.slice(0, 6), summary: summary.slice(0, 5) };
  const text = [...result.steps, ...result.summary].join("");
  const letters = text.match(/\p{L}/gu) || [];
  const latin = text.match(/\p{Script=Latin}/gu) || [];
  if (!letters.length || latin.length / letters.length < 0.8) return null;
  return result;
}

function state(record) {
  const steps = Array.isArray(record.steps) ? record.steps : [];
  const prep = record.prep || {};
  const items = steps.map((text, i) => ({
    text,
    checked: Boolean(record.checks?.[i]),
    kind: prep.items?.[i]?.kind || "default",
    aliases: [...(prep.items?.[i]?.aliases || [])],
  }));
  return {
    items,
    removed: [...(prep.removed || [])],
    generated: Boolean(prep.generated),
  };
}

function write(record, st, extra = {}) {
  return {
    ...record,
    steps: st.items.map((i) => i.text),
    checks: st.items.map((i) => i.checked),
    prep: {
      ...(record.prep || {}),
      items: st.items.map(({ kind, aliases }) => (aliases.length ? { kind, aliases } : { kind })),
      removed: st.removed.slice(-60),
      generated: st.generated,
      ...extra,
    },
  };
}

const matches = (item, text) =>
  similarSteps(item.text, text) || item.aliases.some((a) => similarSteps(a, text));

function canAdd(st, text, fuzzy = true) {
  if (st.removed.some((r) => (fuzzy ? similarSteps(r, text) : normalizeStep(r) === normalizeStep(text))))
    return false;
  return !st.items.some((i) =>
    fuzzy ? matches(i, text) : normalizeStep(i.text) === normalizeStep(text),
  );
}

export function preparationTurns(record) {
  return (record?.turns || []).filter((t) => t && t.key !== "hello");
}

export function needsPreparation(record) {
  const turns = preparationTurns(record);
  return turns.length > 0 && (!record.prep || record.prep.turnCount !== turns.length);
}

export function mergePreparation(record, data) {
  const valid = validatePreparation(data);
  if (!valid) return fallbackPreparation(record);
  const st = state(record);
  // The first successful generation replaces untouched topic-based reminders.
  st.items = st.items
    .filter((i) => i.kind !== "default" || i.checked)
    .map((i) => (i.kind === "default" ? { ...i, kind: "custom" } : i));
  for (const text of valid.steps) {
    if (st.items.length >= AUTO_LIMIT) break;
    if (canAdd(st, text)) st.items.push({ text, checked: false, kind: "generated", aliases: [] });
  }
  st.generated = true;
  return write(
    { ...record, summary: valid.summary },
    st,
    { status: "generated", turnCount: preparationTurns(record).length },
  );
}

export function fallbackPreparation(record) {
  const st = state(record);
  // Keep whatever is already there: topic-based steps the matter started with,
  // earlier generated steps, and every user change.
  if (!st.generated && !st.items.length && !st.removed.length) {
    for (const text of prepare(record.question || "", record.key).steps)
      st.items.push({ text, checked: false, kind: "default", aliases: [] });
  }
  return write(record, st, { status: "fallback", turnCount: preparationTurns(record).length });
}

export function editStep(record, index, value) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim().slice(0, 200);
  if (!text) return record;
  const st = state(record);
  const item = st.items[index];
  if (!item || item.text === text) return record;
  if (st.items.some((x, i) => i !== index && normalizeStep(x.text) === normalizeStep(text))) return record;
  item.aliases.push(item.text);
  item.aliases = item.aliases.slice(-10);
  item.text = text;
  item.kind = "custom";
  return write(record, st);
}

export function addStep(record, value) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim().slice(0, 200);
  const st = state(record);
  if (!text || st.items.length >= MAX_STEPS) return record;
  if (st.items.some((i) => normalizeStep(i.text) === normalizeStep(text))) return record;
  st.removed = st.removed.filter((r) => normalizeStep(r) !== normalizeStep(text));
  st.items.push({ text, checked: false, kind: "custom", aliases: [] });
  return write(record, st);
}

export function removeStep(record, index) {
  const st = state(record);
  if (!st.items[index]) return record;
  const [item] = st.items.splice(index, 1);
  st.removed.push(item.text, ...item.aliases);
  return write(record, st);
}

export function toggleStep(record, index) {
  const st = state(record);
  const item = st.items[index];
  if (!item) return record;
  item.checked = !item.checked;
  // Once the user has interacted with a default reminder, keep it.
  if (item.kind === "default") item.kind = "custom";
  return write(record, st);
}

export const isLocalOnly = (turn) => ["danger", "fraud"].includes(turn?.key);

export const MAX_PREPARE_BODY = 24000;

export function preparationPayload(record) {
  const turns = preparationTurns(record)
    .filter((t) => !isLocalOnly(t) && t.key !== "schemes")
    .map((t) => ({
      question: redactText(String(t.question || "")).slice(0, 800),
      answer: redactText(String(t.generated?.answer || t.answer || "")).slice(0, 1200),
    }));
  const recent = turns.slice(-6);
  const payload = {
    key: record.key || "other",
    turns: recent,
    existing: (record.prep?.generated ? record.steps || [] : (record.steps || []).filter(
      (_, i) => record.checks?.[i] || record.prep?.items?.[i]?.kind === "custom",
    )).slice(-30).map((s) => redactText(s)),
    removed: (record.prep?.removed || []).slice(-30).map((s) => redactText(s)),
    previousSummary: (record.summary || []).slice(0, 5).map((s) => redactText(s)),
  };
  const size = () => new TextEncoder().encode(JSON.stringify(payload)).byteLength;
  while (size() > MAX_PREPARE_BODY && payload.turns.length > 1) payload.turns.shift();
  while (size() > MAX_PREPARE_BODY && payload.removed.length) payload.removed.shift();
  while (size() > MAX_PREPARE_BODY && payload.existing.length) payload.existing.shift();
  return payload;
}
