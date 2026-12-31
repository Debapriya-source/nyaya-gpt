export const catalogue = [
  [
    "PMJJBY",
    "Life insurance",
    "Insurance",
    18,
    50,
    "₹436 a year",
    "Check waiting periods, bank participation and consent.",
    "https://www.financialservices.gov.in/pradhan-mantri-jeevan-jyoti-bima-yojana-pmjjby",
    { account: "Yes" },
  ],
  [
    "PMSBY",
    "Accident insurance",
    "Insurance",
    18,
    70,
    "₹20 a year",
    "Check disability definitions, age cut-off and auto-debit.",
    "https://www.financialservices.gov.in/pmsby",
    { account: "Yes" },
  ],
  [
    "Atal Pension Yojana",
    "Retirement pension",
    "Pension",
    18,
    40,
    "Depends on age and pension chosen",
    "Confirm citizenship, account type and tax history.",
    "https://financialservices.gov.in/atal-pension-yojana",
    { account: "Yes", tax: "No" },
  ],
  [
    "Ujjwala Yojana",
    "Household LPG connection",
    "Household",
    18,
    null,
    "Verify support with distributor",
    "Confirm household declaration and connection records.",
    "https://www.pmuy.gov.in/",
    { gender: "Woman", poor: "Yes", lpg: "No" },
  ],
  [
    "Ayushman Bharat PM-JAY",
    "Senior health cover · 70+ route",
    "Health",
    70,
    null,
    "Verify current terms",
    "Confirm age record and other public health coverage.",
    "https://nha.gov.in/img/resources/English_FAQs_related_to_the_benefits_for_senior_citizens.pdf",
    {},
  ],
];
const facts = {
    gender: "woman applicant",
    account: "account held",
    tax: "no income tax history",
    poor: "household criteria met",
    lpg: "no LPG connection",
  },
  fields = {
    gender: "applicant category",
    account: "account",
    tax: "tax history",
    poor: "household criteria",
    lpg: "LPG status",
  };
export function check(i, profile) {
  let d = catalogue[i],
    v = +profile.age,
    why = ["Age " + v];
  if (!Number.isInteger(v) || v < 18 || v > 120) return null;
  let missing = [];
  if (v < d[3] || (d[4] && v > d[4])) return null;
  if (v === d[4]) missing.push("age cut-off");
  for (let [k, x] of Object.entries(d[8])) {
    if (["Unsure", "Prefer not to say", "Another gender"].includes(profile[k]))
      missing.push(fields[k]);
    else if (profile[k] !== x) return null;
    else why.push(facts[k]);
  }
  return (
    why.join(" · ") + (missing.length ? " — Check " + missing.join(", ") : "")
  );
}
