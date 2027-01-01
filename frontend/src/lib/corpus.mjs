// Server-only law corpus. Import this module only from server routes.
import acts from "./corpus_acts.json" with { type: "json" };
import constitution from "./constitution_text.json" with { type: "json" };

export const ACTS = {
  BNS: { name: "Bharatiya Nyaya Sanhita, 2023", label: "BNS" },
  BNSS: { name: "Bharatiya Nagarik Suraksha Sanhita, 2023", label: "BNSS" },
  BSA: { name: "Bharatiya Sakshya Adhiniyam, 2023", label: "BSA" },
  CONST: { name: "Constitution of India", label: "Constitution" },
};

export const sources = {
  BNS: acts.BNS.source,
  BNSS: acts.BNSS.source,
  BSA: acts.BSA.source,
  CONST: constitution.source,
  constitutionEdition: constitution.edition,
};

export function recordURL(act, number) {
  if (act === "CONST") return constitution.source;
  return acts[act].source + "#" + number;
}

export function citeLabel(act, number) {
  return act === "CONST" ? "Constitution Art. " + number : act + " s." + number;
}

const records = [];
for (const act of ["BNS", "BNSS", "BSA"])
  for (const [number, s] of Object.entries(acts[act].sections))
    records.push({
      id: act + ":" + number,
      act,
      number,
      title: s.title,
      text: s.text,
      part: null,
      url: recordURL(act, number),
    });
for (const [number, a] of Object.entries(constitution.articles))
  records.push({
    id: "CONST:" + number,
    act: "CONST",
    number,
    title: a.title,
    text: a.text,
    part: a.part,
    url: constitution.source,
  });

const byId = new Map(records.map((r) => [r.id, r]));
export const getRecord = (id) => byId.get(id);
export const allRecords = () => records;
