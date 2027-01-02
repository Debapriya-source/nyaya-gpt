import { prepare, topics } from "./guide.mjs";
import { canGenerateTitle } from "./titles.mjs";

export function greeting(q) {
  return /^(?:(?:hi+|hey+|hello|namaste|नमस्ते|good (?:morning|afternoon|evening))(?:\s+(?:there|nyaya(?:gpt)?))?|👋)[\s.!?,🙏👋]*$/iu.test(
    q.trim(),
  );
}

export function appendTurn(previous, turn, id) {
  const turns = [...(previous?.turns ?? []), turn];
  const first =
    turns.find((t) => t.key !== "hello" && t.key !== "other") ??
    turns.find((t) => t.key !== "hello") ??
    turn;
  const base = prepare(first.question, first.key);
  const name =
    first.key === "hello"
      ? "New conversation"
      : first.key === "lookup" && first.evidence.exact
        ? "BNS §" + first.evidence.ids[0]
        : first.question
            .replace(/^(hi|hey|hello)\b[,!\s]+/i, "")
            .replace(/\s+/g, " ")
            .slice(0, 64);
  const upgrade = previous?.key === "hello" || previous?.key === "other";
  return {
    ...base,
    ...previous,
    id,
    turns,
    key: first.key,
    question: first.question,
    title:
      previous &&
      (previous.scheme ||
        !canGenerateTitle(previous) ||
        (previous.title_source === "auto" && previous.title_generated))
        ? previous.title
        : name || topics[first.key][0],
    ...(!previous
      ? { title_source: "auto", title_generated: false }
      : previous.title_source === "user" || (previous.renamed && !previous.scheme)
        ? { title_source: "user" }
        : canGenerateTitle(previous)
          ? { title_source: "auto" }
          : previous.scheme
            ? {}
            : { title_source: "user" }),
    ...(upgrade && !previous.checks.some(Boolean) && !previous.prep
      ? { steps: base.steps, checks: base.checks }
      : {}),
  };
}

// The model sometimes ends with the disclaimer that the reply footer already shows.
const DISCLAIMER_TAIL =
  /[\s*_(\[]*general information only,?\s*not legal advice[.!]?[\s*_)\]]*$/i;

export function stripDisclaimer(text) {
  return typeof text === "string" ? text.replace(DISCLAIMER_TAIL, "").trimEnd() : text;
}
