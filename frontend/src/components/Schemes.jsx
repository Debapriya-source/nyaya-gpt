"use client";
import { useEffect, useRef, useState } from "react";
import { STATES } from "./Profile";
import {
  STATUS_OPTIONS,
  INCOME_OPTIONS,
  CASTE_OPTIONS,
  ageFromDob,
} from "../lib/scheme-eligibility.mjs";

const GENDER_OPTIONS = [
  ["", "Prefer not to say"],
  ["woman", "Woman"],
  ["man", "Man"],
  ["another_gender", "Another gender"],
];

const DISABILITY_OPTIONS = [
  ["no", "No"],
  ["yes", "Yes"],
  ["", "Show all (include disability schemes)"],
];

const PAGE_SIZE = 24;

function initialForm(hint) {
  const age = hint?.date_of_birth ? ageFromDob(hint.date_of_birth) : null;
  const gender =
    hint?.gender && hint.gender !== "prefer_not_to_say" ? hint.gender : "";
  const state = hint?.state && STATES.includes(hint.state) ? hint.state : "";
  return {
    age: age !== null ? String(age) : "",
    state,
    gender,
    status: "",
    income: "",
    caste: "",
    disability: "no",
    q: "",
  };
}

function buildQuery(form, { category, level, offset }) {
  const params = new URLSearchParams();
  if (form.age !== "") params.set("age", String(form.age).trim());
  if (form.state) params.set("state", form.state);
  if (form.gender) params.set("gender", form.gender);
  if (form.status) params.set("status", form.status);
  if (form.income) params.set("income", form.income);
  if (form.caste) params.set("caste", form.caste);
  if (form.disability) params.set("disability", form.disability);
  if (form.q.trim()) params.set("q", form.q.trim());
  if (category && category !== "All") params.set("category", category);
  if (level && level !== "All") params.set("level", level);
  params.set("limit", String(PAGE_SIZE));
  params.set("offset", String(offset || 0));
  return "/api/schemes?" + params.toString();
}

export default function Schemes({ hint, onAsk, prefill } = {}) {
  const [form, setForm] = useState(() => initialForm(hint));
  const [submitted, setSubmitted] = useState(null);
  const [category, setCategory] = useState("All");
  const [level, setLevel] = useState("All");
  const [data, setData] = useState(null);
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState("");
  const resultsRef = useRef(null);

  const prefilled = Boolean(
    hint && (hint.date_of_birth || hint.state || (hint.gender && hint.gender !== "prefer_not_to_say")),
  );

  async function runSearch(nextForm, { nextCategory = "All", nextLevel = "All", offset = 0, append = false, scroll = false } = {}) {
    if (append) setLoadingMore(true);
    else setLoading(true);
    setError("");
    try {
      const res = await fetch(
        buildQuery(nextForm, { category: nextCategory, level: nextLevel, offset }),
      );
      if (!res.ok) throw new Error("Search failed");
      const json = await res.json();
      setData(json);
      setItems((prev) => (append ? [...prev, ...(json.schemes || [])] : json.schemes || []));
      setSubmitted(nextForm);
      setCategory(nextCategory);
      setLevel(nextLevel);
      if (scroll && resultsRef.current) {
        resultsRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch {
      setError("Could not load schemes right now. Please try again.");
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }

  // If the signed-in user already has profile details, pre-run their search once.
  useEffect(() => {
    if (prefilled) {
      runSearch(initialForm(hint), { nextCategory: "All", nextLevel: "All", offset: 0 });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!prefill?.filters) return;
    const f = prefill.filters;
    const next = {
      age: f.age !== undefined && f.age !== null ? String(f.age) : "",
      state: STATES.includes(f.state) ? f.state : "",
      gender: f.gender || "",
      status: f.status || "",
      income: f.income || "",
      caste: f.caste || "",
      disability: f.disability ?? "no",
      q: f.q || "",
    };
    const timer = setTimeout(() => {
      setForm(next);
      runSearch(next, { nextCategory: "All", nextLevel: next.state ? "All" : "Central", offset: 0 });
    }, 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefill]);

  function updateField(key, value) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  function onSubmit(e) {
    e.preventDefault();
    runSearch(form, { nextCategory: "All", nextLevel: "All", offset: 0, scroll: true });
  }

  function onReset() {
    const fresh = {
      age: "",
      state: "",
      gender: "",
      status: "",
      income: "",
      caste: "",
      disability: "no",
      q: "",
    };
    setForm(fresh);
    setSubmitted(null);
    setData(null);
    setItems([]);
    setCategory("All");
    setLevel("All");
    setError("");
  }

  function pickCategory(cat) {
    if (!submitted) return;
    runSearch(submitted, { nextCategory: cat, nextLevel: level, offset: 0 });
  }

  function pickLevel(lvl) {
    if (!submitted) return;
    runSearch(submitted, { nextCategory: category, nextLevel: lvl, offset: 0 });
  }

  function loadMore() {
    if (!submitted || !data?.hasMore || loadingMore) return;
    runSearch(submitted, {
      nextCategory: category,
      nextLevel: level,
      offset: items.length,
      append: true,
    });
  }

  const capturedLabel = data?.captured
    ? new Date(data.captured).toLocaleDateString("en-IN", {
        day: "numeric",
        month: "short",
        year: "numeric",
      })
    : "";

  return (
    <div className="schemesPage">
      <div className="schemesHead">
        <h1>Government scheme finder</h1>
        <p>
          Enter your age, state and background to find central and state
          government schemes you may qualify for — including scholarships,
          pensions, insurance, housing, farming and unemployment support.
        </p>
      </div>

      {prefilled && (
        <p className="subtle schemeNotice" role="status">
          Prefilled from your saved profile. You can adjust any field below
          before searching.
        </p>
      )}

      <form className="schemeForm" onSubmit={onSubmit} aria-label="Scheme eligibility form">
        <div className="fields schemeFields">
          <label>
            Age (years)
            <input
              type="number"
              name="age"
              min="0"
              max="120"
              inputMode="numeric"
              placeholder="e.g. 25"
              value={form.age}
              onChange={(e) => updateField("age", e.target.value)}
            />
          </label>

          <label>
            State / Union Territory
            <select
              name="state"
              value={form.state}
              onChange={(e) => updateField("state", e.target.value)}
            >
              <option value="">All India (Central &amp; all states)</option>
              {STATES.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>

          <label>
            Gender
            <select
              name="gender"
              value={form.gender}
              onChange={(e) => updateField("gender", e.target.value)}
            >
              {GENDER_OPTIONS.map(([val, label]) => (
                <option key={val || "any"} value={val}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Occupation / Status
            <select
              name="status"
              value={form.status}
              onChange={(e) => updateField("status", e.target.value)}
            >
              {STATUS_OPTIONS.map(([val, label]) => (
                <option key={val || "any"} value={val}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Annual family income
            <select
              name="income"
              value={form.income}
              onChange={(e) => updateField("income", e.target.value)}
            >
              {INCOME_OPTIONS.map(([val, label]) => (
                <option key={val || "any"} value={val}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Social category
            <select
              name="caste"
              value={form.caste}
              onChange={(e) => updateField("caste", e.target.value)}
            >
              {CASTE_OPTIONS.map(([val, label]) => (
                <option key={val || "any"} value={val}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Person with disability
            <select
              name="disability"
              value={form.disability}
              onChange={(e) => updateField("disability", e.target.value)}
            >
              {DISABILITY_OPTIONS.map(([val, label]) => (
                <option key={val || "all"} value={val}>
                  {label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Keyword (optional)
            <input
              type="search"
              name="q"
              placeholder="e.g. insurance, pension, BHARSHA"
              value={form.q}
              onChange={(e) => updateField("q", e.target.value)}
            />
          </label>
        </div>

        <div className="row schemeActions">
          <button type="submit" className="action" disabled={loading}>
            {loading ? "Searching…" : "Find eligible schemes →"}
          </button>
          <button type="button" className="outline" onClick={onReset}>
            Reset
          </button>
        </div>
      </form>

      {error && (
        <p className="subtle" role="alert">
          {error}
        </p>
      )}

      <div ref={resultsRef} className="schemeResults">
        {data && (
          <>
            <div className="schemeSummary" role="status">
              <div>
                <strong>
                  {data.total.toLocaleString("en-IN")} matching{" "}
                  {data.total === 1 ? "scheme" : "schemes"}
                </strong>
                {category !== "All" ? (
                  <span>
                    {" "}
                    in {category}
                    {submitted?.state ? ` for ${submitted.state}` : ""}
                  </span>
                ) : submitted?.state ? (
                  <span>
                    {" "}
                    for {submitted.state} ({data.stateCount} state ·{" "}
                    {data.centralCount} central)
                  </span>
                ) : (
                  <span>
                    {" "}
                    ({data.centralCount} central · {data.stateCount} state)
                  </span>
                )}
              </div>
              <small>
                Source:{" "}
                <a
                  className="link"
                  href="https://www.myscheme.gov.in/"
                  target="_blank"
                  rel="noreferrer"
                >
                  myScheme.gov.in ↗
                </a>
                {capturedLabel ? ` · Updated ${capturedLabel}` : ""} ·{" "}
                {data.catalogTotal.toLocaleString("en-IN")} schemes indexed.
                Matches are indicative — verify full eligibility on the official
                scheme page before applying.
              </small>
            </div>

            {submitted?.state && (
              <div className="schemeTabs" role="tablist" aria-label="Filter by government level">
                {[
                  ["All", `All (${data.unfilteredTotal})`],
                  ["State", `${submitted.state} (${data.stateCount})`],
                  ["Central", `Central (${data.centralCount})`],
                ].map(([val, label]) => (
                  <button
                    key={val}
                    type="button"
                    role="tab"
                    aria-selected={level === val}
                    className={"schemeTab" + (level === val ? " activeTab" : "")}
                    onClick={() => pickLevel(val)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}

            {data.categories?.length > 0 && (
              <div className="schemeChips" aria-label="Filter by category">
                <button
                  type="button"
                  className={"schemeChip" + (category === "All" ? " activeChip" : "")}
                  onClick={() => pickCategory("All")}
                >
                  All ({data.unfilteredTotal})
                </button>
                {data.categories.map((c) => (
                  <button
                    key={c.name}
                    type="button"
                    className={"schemeChip" + (category === c.name ? " activeChip" : "")}
                    onClick={() => pickCategory(c.name)}
                  >
                    {c.name} ({c.count})
                  </button>
                ))}
              </div>
            )}

            {items.length === 0 ? (
              <p className="subtle">
                No schemes matched all selected filters. Try choosing “All” for
                category or clearing a filter.
              </p>
            ) : (
              <div className="schemeList">
                {items.map((s) => (
                  <article key={s.id} className="schemeCard">
                    <div className="schemeCardTop">
                      <span
                        className={
                          "schemeBadge " +
                          (s.level === "State" ? "badgeState" : "badgeCentral")
                        }
                      >
                        {s.level === "State"
                          ? s.states?.[0] || "State"
                          : "Central"}
                      </span>
                      {s.categories?.[0] && (
                        <span className="schemeCat">{s.categories[0]}</span>
                      )}
                    </div>

                    <h3>
                      <a
                        className="schemeTitleLink"
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                      >
                        {s.name}
                      </a>
                    </h3>

                    {s.ministry && (
                      <small className="schemeMinistry">{s.ministry}</small>
                    )}

                    {s.desc && <p className="schemeDesc">{s.desc}</p>}

                    {s.reasons?.length > 0 && (
                      <div className="schemeReasons" aria-label="Why it matched">
                        {s.reasons.map((r, i) => (
                          <span key={i} className="schemeReason">
                            ✓ {r}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="schemeCardFoot">
                      <a
                        className="link"
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                      >
                        Official details ↗
                      </a>
                      {onAsk && (
                        <button
                          type="button"
                          className="outline schemeAsk"
                          aria-label={"Ask about " + s.name}
                          onClick={() =>
                            onAsk(s, {
                              age: submitted?.age ?? form.age,
                              state: submitted?.state ?? form.state,
                              gender: submitted?.gender ?? form.gender,
                            })
                          }
                        >
                          Ask about this
                        </button>
                      )}
                      {s.age && (s.age[0] > 0 || s.age[1] < 99) && (
                        <small>
                          Age {s.age[0]}–{s.age[1]}
                        </small>
                      )}
                    </div>
                  </article>
                ))}
              </div>
            )}

            {data.hasMore && (
              <div className="schemeMore">
                <button
                  type="button"
                  className="outline"
                  onClick={loadMore}
                  disabled={loadingMore}
                >
                  {loadingMore
                    ? "Loading more…"
                    : `Show more schemes (${items.length} of ${data.total})`}
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
