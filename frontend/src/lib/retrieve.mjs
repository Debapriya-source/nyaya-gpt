import index from "./bns.json" with { type: "json" };
export const commencement =
  "https://www.mha.gov.in/files/whats_new_documents/BhartiyaNyayaSanhita_24022024.pdf#page=2";
export const sectionURL = (id) => index.source + "#" + id;
export const heading = (id) => index.entries[id];
const tokens = (s) => s.toLowerCase().match(/[a-z]{4,}/g) || [];
const docs = Object.entries(index.entries).map(([id, title]) => ({
  id,
  title: tokens(title),
  body: index.terms[id],
  length: Object.values(index.terms[id]).reduce((a, b) => a + b, 0),
}));
const avg = docs.reduce((sum, d) => sum + d.length, 0) / docs.length;
const stop = new Set(
  tokens(
    "what does section under which about explain punishment penalty give please india indian question criminal apply could should would anyone someone somebody person bharatiya nyaya sanhita from this that when there with have will been were want know need tell help just taken affecting legal article advice general assistance common meaning define example examples",
  ),
);
function ranked(q) {
  const words = [...new Set(tokens(q).filter((w) => !stop.has(w)))].slice(
    0,
    35,
  );
  const scores = new Map();
  for (const w of words) {
    const found = docs.filter(
      (d) => d.title.includes(w) || Object.hasOwn(d.body, w),
    );
    if (!found.length || found.length > 90) continue;
    const idf = Math.log(
      1 + (docs.length - found.length + 0.5) / (found.length + 0.5),
    );
    for (const d of found) {
      const f = d.body[w] || 0;
      const phrase = index.entries[d.id].toLowerCase().split(/ and |, /)[0];
      const s =
        (phrase.length > 4 && q.includes(phrase) ? 3 : 0) +
        idf *
          ((d.title.includes(w) ? 4 / Math.sqrt(d.title.length) : 0) +
            (f * 2.2) / (f + 1.2 * (0.25 + (0.75 * d.length) / avg)));
      const prev = scores.get(d.id) || {
        id: d.id,
        score: 0,
        seen: 0,
        title: false,
      };
      prev.score += s;
      prev.seen++;
      prev.title ||= d.title.includes(w);
      scores.set(d.id, prev);
    }
  }
  return [...scores.values()]
    .filter((r) => r.title || r.seen >= 2)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .map((r) => r.id);
}
const hold = (reason) => ({ key: "hold", reason, ids: [] });
export function retrieve(input) {
  const q = input.toLowerCase().trim().replace(/\s+/g, " ");
  const article = /\bart(?:icle)?s?\.?\s*(\d+[a-z]*)\b/.exec(q);
  const act = /\bbns\b|bharatiya nyaya sanhita/.test(q);
  const sec = /\b(?:sections?|sec\.?|s\.)\s*|§\s*/g;
  if (
    /\b(?:unsafe|attack|attacked|attacking|emergency|suicidal|suicide|violence|abuse|danger|threats|threatened|threatening|blackmailing)\b|kill me|hurt me|being followed|following me|threats? to/.test(
      q,
    )
  )
    return { key: "danger" };
  if (
    /\b(?:upi|otp|scam|financial fraud|online fraud|cyber fraud|cybercrime)\b/.test(
      q,
    )
  )
    return { key: "fraud" };
  if (/\b(?:scheme|schemes|yojana|pmjjby|pmsby)\b/.test(q) && !act)
    return { key: "schemes" };
  if (
    /\b(?:ipc|bnss|bsa|indian penal code|crpc|it act|companies act|contract act|civil procedure|pocso|evidence act|cpc)\b/.test(
      q,
    )
  )
    return hold(
      "That law is outside this collection. A section number can mean something different in another Act.",
    );
  if (article) {
    if (
      act ||
      q.match(/\d+/g)?.length > 1 ||
      /\d+\s*\(/.test(q) ||
      /\b(?:[12]\d{3})\b/.test(q)
    )
      return hold(
        "Please ask about one whole constitutional article at a time. I cannot verify a specific clause or a historical version here.",
      );
    const key = { 14: "equality", 19: "speech", 21: "liberty" }[article[1]];
    return key
      ? { key }
      : hold(
          "I can explain only Articles 14, 19 and 21 in this edition. I will not substitute a nearby article.",
        );
  }
  if (!act && !sec.test(q)) {
    if (/equality before|equal protection/.test(q)) return { key: "equality" };
    if (/freedom of speech|freedom of expression/.test(q))
      return { key: "speech" };
    if (/personal liberty|right to life/.test(q)) return { key: "liberty" };
  }
  if (
    !act &&
    (/\b(?:sec(?:tion)?s?\.?\s*\d|s\.\s*\d)|§/.test(q) || /^\d+$/.test(q))
  )
    return hold(
      "Which law do you mean? Include the Act and number, for example “BNS section 303”.",
    );
  if (
    /\b(?:19\d\d|20\d\d)\b/.test(
      q.replace(/(?:bharatiya nyaya sanhita|bns),?\s+2023\b/g, ""),
    ) ||
    /\bbefore commencement\b/.test(q)
  )
    return hold(
      "A date may change the applicable law. I cannot determine the governing version or transition rules for this incident.",
    );
  if (act && /\d/.test(q)) {
    const cleaned = q.replace(
      /(?:bharatiya nyaya sanhita|bns),?\s+2023\b/g,
      "bns",
    );
    const nums = cleaned.match(/\d+[a-z]*/g) || [];
    if (
      nums.length !== 1 ||
      !heading(nums[0]) ||
      /\d+\s*[-(]/.test(cleaned) ||
      !/(?:\bbns|\bs\.|\bsec(?:tion)?s?\.?|§|bharatiya nyaya sanhita)\s*\d/.test(
        cleaned,
      )
    )
      return hold(
        "Please specify one full BNS section from 1 to 358. I cannot verify individual clauses, monetary thresholds or multiple provisions in one request.",
      );
    const id = nums[0];
    return { key: id === "303" ? "theft" : "lookup", ids: [id], exact: true };
  }
  if (
    !act &&
    /\b(?:bail|fir|employer|rent|landlord|lease|salary|wages|divorce|custody|refund|consumer|employment|tenancy|deposit|eviction)\b/.test(
      q,
    )
  )
    return { key: "other" };
  // Everyday language only selects readings, never findings of guilt.
  if (
    /\b(?:forged|faked|counterfeit)\b.*(?:signature|documents?|deed|certificate)/.test(
      q,
    )
  )
    return { key: "lookup", ids: ["335", "336"] };
  if (/\b(?:robbed|mugged)\b/.test(q)) return { key: "lookup", ids: ["309"] };
  if (/\b(?:abducted|kidnapped)\b/.test(q))
    return { key: "lookup", ids: ["137", "138"] };
  if (
    /(?:grabbed|yanked|snatched).*(?:bag|wallet|mobile|phone|chain|purse)/.test(
      q,
    )
  )
    return { key: "lookup", ids: ["304", "303"] };
  if (/(?:spreading|published|posting).*(?:lies|false allegations)/.test(q))
    return { key: "lookup", ids: ["356"] };
  if (/(?:tricked|deceived).*(?:money|paying|transfer)/.test(q))
    return { key: "lookup", ids: ["318"] };
  if (/snatch(?:ed|ing)?\b/.test(q))
    return { key: "lookup", ids: ["304", "303"] };
  if (
    /\b(?:stolen|stole|steal|theft)\b|(?:missing|lost|took|taken).*(?:phone|bag|bike|wallet|bicycle|mobile|laptop|purse)|(?:phone|bag|bike|wallet|bicycle|mobile|laptop|purse).*(?:missing|lost|taken|disappeared)/.test(
      q,
    )
  ) {
    if (/identity theft|data theft|electricity theft|password/.test(q))
      return { key: "other" };
    if (
      !act &&
      /phone|wallet|bike|bag|mobile|bicycle|laptop|purse/.test(q) &&
      !/robbery|force|dwelling/.test(q)
    )
      return { key: "theft", ids: ["303"], incident: true };
    const ids = ranked(q.replace(/\b(stolen|stole|steal)\b/g, "theft"));
    if (ids.length && ids[0] !== "303")
      return { key: "lookup", ids: [...new Set([...ids, "303"])] };
    return {
      key: "theft",
      ids: ["303"],
      incident: !act && !/definition|define|explain|meaning|what is/.test(q),
    };
  }
  if (
    !act &&
    !/\b(?:wrongful (?:confinement|restraint)|culpable homicide|breach of trust|defamation|intimidation|extortion|dacoity|kidnapping|abduction|trafficking|stalking|organised crime|organized crime|dowry death|murder|robbery|trespass|forgery|cheating|mischief|bigamy|criminal conspiracy|counterfeiting|sexual harassment)\b/.test(
      q,
    )
  )
    return { key: "other" };
  const ids = ranked(q);
  return ids.length ? { key: "lookup", ids } : { key: "other" };
}
