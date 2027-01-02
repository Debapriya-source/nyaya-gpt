// Conversational memory helpers shared by the browser and /api/answer.
//
// Signed-in users send the last few turns of the current chat with each
// question. The server only uses them after verifying the user's Supabase
// session. Guests get no conversational memory.
//
// Seam for later cross-session memory: a signed-in user's saved memories from
// earlier chats could be loaded server-side by user id (see
// loadCrossSessionMemory) and merged into the history before prompting.

export const HISTORY_TURNS = 6;
export const HISTORY_CHARS = 4000;
const MAX_TURN_QUESTION = 800;
const MAX_TURN_ANSWER = 1200;

const clip = (text, max) => (text.length > max ? text.slice(0, max) : text);

// Normalises history from the request body or the chat turns.
// Accepts [{ question, answer }] (answer optional) and legacy ["question"].
// Keeps the most recent turns within the turn and character caps.
export function normalizeHistory(history) {
  if (!Array.isArray(history)) return [];
  const turns = [];
  for (const item of history) {
    if (typeof item === "string") {
      if (item.trim()) turns.push({ question: clip(item.trim(), MAX_TURN_QUESTION), answer: "" });
    } else if (item && typeof item === "object" && typeof item.question === "string" && item.question.trim()) {
      turns.push({
        question: clip(item.question.trim(), MAX_TURN_QUESTION),
        answer: typeof item.answer === "string" ? clip(item.answer.trim(), MAX_TURN_ANSWER) : "",
      });
    }
  }
  const recent = turns.slice(-HISTORY_TURNS);
  let total = recent.reduce((n, t) => n + t.question.length + t.answer.length, 0);
  while (recent.length && total > HISTORY_CHARS) {
    const drop = recent.shift();
    total -= drop.question.length + drop.answer.length;
  }
  return recent;
}

// Builds the history a signed-in client sends: completed turns of this chat.
export function historyFromTurns(turns) {
  return normalizeHistory(
    (Array.isArray(turns) ? turns : [])
      .filter((t) => t && typeof t.question === "string")
      .map((t) => ({
        question: t.question,
        answer: t.generated?.answer || t.answer || "",
      })),
  );
}

const FOLLOW_UP =
  /\b(it|its|that|this|those|these|they|them|their|he|she|his|her|same|again|also|too|instead|second|third|repeat(ed)?|subsequent|next time|what about|how about|and if|what if|why|then)\b/i;

// A short question that refers back to earlier turns, or one that finds
// nothing on its own, is treated as a follow-up.
export function looksLikeFollowUp(question) {
  const words = question.trim().split(/\s+/).length;
  return words <= 14 && FOLLOW_UP.test(question);
}

// Query used for retrieval: the current question, prefixed with recent
// questions when this looks like a follow-up.
export function retrievalQuery(question, history, { force = false } = {}) {
  if (!history?.length) return question;
  if (!force && !looksLikeFollowUp(question)) return question;
  const prior = history.slice(-3).map((t) => t.question).join(" ");
  return (prior + " " + question).slice(-1600);
}

// Earlier turns as chat messages for the model.
export function historyMessages(history, redact = (s) => s) {
  const messages = [];
  for (const t of history || []) {
    messages.push({ role: "user", content: "Question: " + redact(t.question) });
    if (t.answer) messages.push({ role: "assistant", content: redact(t.answer) });
  }
  return messages;
}

// Placeholder for cross-session memory (not implemented yet).
export async function loadCrossSessionMemory() {
  return [];
}

// Keep the complete request below the server's 8 KB body limit, including
// non-Latin text. Drop the oldest turns first.
export function fitAnswerPayload(payload, maxBytes = 8192) {
  const encoder = new TextEncoder();
  const size = (value) => encoder.encode(JSON.stringify(value)).length;
  if (!Array.isArray(payload.history) || size(payload) <= maxBytes) return JSON.stringify(payload);
  const history = [...payload.history];
  while (history.length && size({ ...payload, history }) > maxBytes) history.shift();
  const next = { ...payload, history };
  if (!history.length) delete next.history;
  return JSON.stringify(next);
}
