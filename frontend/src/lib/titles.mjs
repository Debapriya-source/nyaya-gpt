import { topics } from "./guide.mjs";
import { redactText, redactPII } from "./redact.mjs";

export function titleTurns(record) {
  return (Array.isArray(record?.turns) ? record.turns : []).filter(
    (t) =>
      t &&
      typeof t.question === "string" &&
      t.question.trim() &&
      !["hello", "danger", "fraud"].includes(t.key),
  );
}

export function isLegacyAutomaticTitle(record) {
  const title = typeof record?.title === "string" ? record.title : "";
  if (!title || title === "New conversation") return true;
  const questions = [record?.question, ...(record?.turns || []).map((t) => t?.question)].filter(
    (q) => typeof q === "string" && q,
  );
  for (const q of questions) {
    const cleaned = q.replace(/^(hi|hey|hello)\b[,!\s]+/i, "").replace(/\s+/g, " ");
    if ([q.slice(0, 64), q.slice(0, 75), cleaned.slice(0, 64), cleaned.slice(0, 75)].includes(title))
      return true;
  }
  for (const turn of record?.turns || []) {
    if (turn?.key === "lookup" && turn.evidence?.ids && title === "BNS §" + turn.evidence.ids[0])
      return true;
  }
  for (const key of [record?.key, ...(record?.turns || []).map((t) => t?.key)]) {
    if (key && Object.hasOwn(topics, key) && topics[key][0] === title) return true;
  }
  return false;
}

export function canGenerateTitle(record) {
  if (!record || record.scheme || record.renamed || record.title_source === "user") return false;
  if (record.title_source === "auto") return true;
  if (record.renamed) return false;
  return isLegacyAutomaticTitle(record);
}

export function needsAutomaticTitle(record, { refresh = false } = {}) {
  if (!canGenerateTitle(record) || !titleTurns(record).length) return false;
  if (record.title_source !== "auto" || !record.title_generated) return true;
  // Refresh once after the conversation has developed, unless the user renamed it.
  return refresh && titleTurns(record).length >= 4 && (record.title_turn_count || 0) < 4;
}

export function validateTitle(value) {
  if (typeof value !== "string") return null;
  const cleaned = value.replace(/\s+/g, " ").trim()
    .replace(/^title\s*:\s*/i, "")
    .replace(/^["'“‘*#\s]+|["'”’*.!?:;,\s]+$/g, "")
    .trim();
  if (!cleaned || redactPII(cleaned).redacted || /\[[A-Z]+\]/.test(cleaned)) return null;
  let words = cleaned.split(" ");
  if (words.length < 3) return null;
  if (words.length > 6) {
    words = words.slice(0, 6);
    while (words.length > 3 && /^(a|an|and|the|of|for|to|in|on|with|or|from|about|by)$/i.test(words.at(-1)))
      words.pop();
  }
  const title = words.join(" ").replace(/[.,;:!?]+$/, "");
  return title.length <= 80 ? title : null;
}

export function applyAutomaticTitle(record, value, turnCount) {
  const title = validateTitle(value);
  if (!title || !canGenerateTitle(record)) return record;
  return {
    ...record,
    title,
    title_source: "auto",
    title_generated: true,
    title_turn_count: turnCount,
  };
}

export function titleConversation(record) {
  const turns = titleTurns(record);
  const selected = turns.length > 4 ? [turns[0], ...turns.slice(-3)] : turns;
  return selected.map((t) => ({
    question: redactText(t.question).slice(0, 500),
    answer: redactText(String(t.generated?.answer || t.answer || "")).slice(0, 400),
  }));
}
