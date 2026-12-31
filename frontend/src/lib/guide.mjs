import { retrieve, sectionURL } from "./retrieve.mjs";
const constitution =
  "https://www.legislative.gov.in/static/uploads/2025/07/359f70a69695affb9d72f8393102bd2e.pdf";
const bns = sectionURL(303);
export const help = "https://nalsa.gov.in/faqs/";
export const topics = {
  equality: [
    "Equality before the law",
    "Article 14 protects everyone in India against the State denying equality before the law or equal protection of the laws. Applying it to individual facts may require court decisions.",
    "Constitution of India · Article 14",
    constitution + "#page=69",
  ],
  speech: [
    "Freedom of speech",
    "Article 19(1)(a) protects citizens’ freedom of speech and expression. Article 19(2) allows reasonable restrictions on specified grounds. This summary cannot determine whether a particular restriction is lawful.",
    "Constitution of India · Article 19",
    constitution + "#page=75",
  ],
  liberty: [
    "Life and personal liberty",
    "Article 21 protects every person’s life and personal liberty. Depriving someone of either requires a procedure established by law. Specific disputes may depend on court decisions.",
    "Constitution of India · Article 21",
    constitution + "#page=79",
  ],
  theft: [
    "Property and theft",
    "Section 303(1) concerns moving movable property out of someone’s possession without consent, with dishonest intent to take it. Losing an item alone does not establish theft.",
    "Bharatiya Nyaya Sanhita · §303(1)",
    bns,
  ],
  fraud: [
    "Online financial fraud",
    "For suspected financial cyber fraud in India, call 1930 promptly and visit the national cybercrime portal. Never share an OTP or PIN here.",
    "National Cyber Crime Reporting Portal",
    "https://cybercrime.gov.in/",
  ],
  danger: [
    "Immediate safety",
    "If you are in immediate danger in India, call 112 now. Move somewhere safer if you can. You do not need to share more details here.",
    "Ministry of Home Affairs · 112",
    "https://www.mha.gov.in/scheme/dial-112-emergency-response-support-system-erss",
  ],
  lookup: [
    "Relevant BNS provisions",
    "These links are for reading. Their headings alone cannot establish liability, a penalty or a filing deadline.",
    "",
    "",
  ],
  hold: [
    "I need a more precise source",
    "",
    "NALSA · Legal assistance on 15100",
    help,
  ],
  other: [
    "Questions for legal help",
    "I don’t have enough verified material for a reliable answer to that question. I can help organise the facts for a lawyer. If the issue is urgent, seek human help promptly.",
    "NALSA · Legal assistance on 15100",
    help,
  ],
};
export const classify = (text) => retrieve(text).key;
export function prepare(q, key) {
  const steps =
    key === "theft"
      ? [
          "Note the last known time and place",
          "Separate what you saw from assumptions",
          "Find any proof of ownership",
        ]
      : key === "fraud"
        ? [
            "Record the transaction time and reference privately",
            "Keep copies of relevant messages",
          ]
        : [
            "Write a short timeline",
            "List relevant records",
            "Prepare questions for legal assistance",
          ];
  return {
    question: q,
    title: q.slice(0, 75),
    key,
    steps,
    checks: steps.map(() => false),
    notes: "",
    closed: false,
  };
}
