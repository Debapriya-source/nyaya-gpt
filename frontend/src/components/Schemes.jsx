import Directory from "./Directory";
import { useState } from "react";
import { catalogue, check } from "../lib/schemes.mjs";
const yes = ["Unsure", "Yes", "No"];
// Optional profile details (date of birth, gender) prefill the form; the user can change them.
function hintAge(hint) {
  if (!hint?.date_of_birth) return undefined;
  const dob = new Date(hint.date_of_birth + "T00:00:00");
  if (Number.isNaN(dob.getTime())) return undefined;
  const now = new Date();
  let age = now.getFullYear() - dob.getFullYear();
  if (now.getMonth() < dob.getMonth() || (now.getMonth() === dob.getMonth() && now.getDate() < dob.getDate())) age--;
  return age >= 18 && age <= 120 ? age : undefined;
}
const hintGender = (hint) =>
  ({ woman: "Woman", man: "Man", another_gender: "Another gender", prefer_not_to_say: "Prefer not to say" })[hint?.gender];
const questions = [
  ["gender", "Gender", ["Prefer not to say", "Woman", "Man", "Another gender"]],
  ["account", "Bank or post office account?", yes],
  ["tax", "Current or former income taxpayer?", yes],
  ["lpg", "LPG connection in your household?", yes],
  ["poor", "Meet PMUY poor household criteria?", yes],
];
function Source({ item }) {
  return (
    <a className="link" href={item[7]} target="_blank" rel="noreferrer">
      Official rules ↗
    </a>
  );
}
export default function Schemes({ hint } = {}) {
  const [profile, set] = useState(null),
    [mode, view] = useState("form"),
    [chosen, pick] = useState([]),
    [category, filter] = useState("All");
  const ids = catalogue
    .map((_, i) => i)
    .filter(
      (i) =>
        profile &&
        check(i, profile) &&
        (category === "All" || catalogue[i][2] === category),
    );
  const show = (s) => {
    view(s);
    window.scrollTo(0, 0);
  };
  if (mode === "form")
    return (
      <>
        <h1>Find schemes for you</h1>
        <Directory />
        <h2>Check eligibility</h2>
        <p>
          Check five national programmes for new applicants. Your answers stay
          in this tab.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            set(Object.fromEntries(new FormData(e.currentTarget)));
            filter("All");
            pick([]);
            show("results");
          }}
        >
          <div className="fields">
            <label>
              Age in years
              <input
                type="number"
                min="18"
                max="120"
                required
                name="age"
                defaultValue={profile?.age ?? hintAge(hint)}
              />
            </label>
            {questions.map(([k, text, opts]) => (
              <label key={k}>
                {text}
                <select name={k} defaultValue={profile?.[k] ?? (k === "gender" ? hintGender(hint) : undefined)}>
                  {opts.map((o) => (
                    <option key={o}>{o}</option>
                  ))}
                </select>
              </label>
            ))}
          </div>
          <p>
            Gender and household details help screen for Ujjwala. Choose
            “Unsure” to leave a question open.{" "}
            <a
              href="https://www.pmuy.gov.in/"
              className="link"
              target="_blank"
              rel="noreferrer"
            >
              Check household criteria ↗
            </a>
          </p>
          <button className="action">Show suggestions →</button>
        </form>
      </>
    );
  if (mode === "compare")
    return (
      <>
        <button className="link" onClick={() => show("results")}>
          ← Change selection
        </button>
        <h2>Compare schemes</h2>
        <p>Age {profile.age} · New applications</p>
        <div className="tablewrap">
          <table>
            <tbody>
              {[
                "Programme",
                "Purpose",
                "Entry age",
                "Cost",
                "Profile fit",
                "Verify first",
                "Source",
              ].map((name, r) => (
                <tr key={name}>
                  <th>{name}</th>
                  {chosen.map((i) => {
                    const d = catalogue[i];
                    return (
                      <td key={i}>
                        {
                          [
                            d[0],
                            d[1],
                            d[3] + (d[4] ? "–" + d[4] : "+"),
                            d[5],
                            check(i, profile),
                            d[6],
                            <Source key={i} item={d} />,
                          ][r]
                        }
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Terms and exclusions apply. Check current conditions with each
          authority.
        </p>
      </>
    );
  return (
    <>
      <div className="row spread">
        <h1>Suggested schemes</h1>
        <button className="outline" onClick={() => show("form")}>
          Edit profile
        </button>
      </div>
      <p>
        Age {profile.age} · {ids.length} results from five programmes. This
        initial screen does not confirm eligibility.{" "}
        <a
          className="link"
          href="https://www.myscheme.gov.in/"
          target="_blank"
          rel="noreferrer"
        >
          Explore more on myScheme ↗
        </a>
      </p>
      <label>
        Category
        <select value={category} onChange={(e) => filter(e.target.value)}>
          {["All", "Insurance", "Pension", "Household", "Health"].map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
      </label>
      {ids.map((i) => {
        const d = catalogue[i],
          selected = chosen.includes(i);
        return (
          <div key={i} className="item">
            <div>
              <div className="category">{d[1]}</div>
              <h3>{d[0]}</h3>
              <p>{check(i, profile)}</p>
              <small>
                {d[5]} · <Source item={d} />
              </small>
            </div>
            <label className="pick">
              <input
                type="checkbox"
                aria-label={"Compare " + d[0]}
                checked={selected}
                disabled={!selected && chosen.length >= 3}
                onChange={() =>
                  pick(
                    selected ? chosen.filter((x) => x !== i) : [...chosen, i],
                  )
                }
              />{" "}
              Compare
            </label>
          </div>
        );
      })}
      {!ids.length && (
        <p>
          No matches here. Try another category or check the official portal.
        </p>
      )}
      <div className="toolbar">
        <span>{chosen.length} of 3 selected</span>
        <button
          className="action"
          disabled={chosen.length < 2}
          onClick={() => show("compare")}
        >
          Compare →
        </button>
      </div>
    </>
  );
}
