"use client";
import { useState, useEffect, useRef } from "react";
import Schemes from "./Schemes";
import {
  retrieve,
  heading,
  sectionURL,
  commencement,
} from "../lib/retrieve.mjs";
import { topics, prepare, help } from "../lib/guide.mjs";
const icons = [
  "M4 4h16v13H9l-5 4z M8 9h8M8 12h5",
  "M3 9h18L12 3zM5 12v6m7-6v6m7-6v6M3 21h18",
  "M3 6h7l2 3h9v11H3zM3 6V4h7l2 2h7v3",
];
function Orbit() {
  return (
    <svg className="orbit" viewBox="0 0 100 100" aria-hidden="true">
      {Array.from({ length: 32 }, (_, i) => (
        <ellipse
          key={i}
          cx="50"
          cy="37"
          rx="17"
          ry="32"
          fill="none"
          stroke={"hsl(" + (230 + i * 1.7) + " 60% 51%)"}
          strokeWidth=".85"
          transform={"rotate(" + i * 11.25 + " 50 50)"}
        />
      ))}
    </svg>
  );
}
function Library({ records, open }) {
  const [q, search] = useState(""),
    [filter, set] = useState("Open"),
    [start, offset] = useState(0);
  const hits = records.filter(
    (r) =>
      (filter === "All" || (filter === "Archived") === r.closed) &&
      [r.title, r.question, r.notes, ...r.steps]
        .join(" ")
        .toLowerCase()
        .includes(q.trim().toLowerCase()),
  );
  return (
    <>
      <h1>My matters</h1>
      <p>
        Each saved question has its own notes and checklist. Refreshing clears
        this session.
      </p>
      <div className="filters">
        <label>
          Search matters
          <input
            value={q}
            onChange={(e) => {
              search(e.target.value);
              offset(0);
            }}
            placeholder="Title, note or task"
          />
        </label>
        <label>
          Status
          <select
            value={filter}
            onChange={(e) => {
              set(e.target.value);
              offset(0);
            }}
          >
            <option>Open</option>
            <option>Archived</option>
            <option>All</option>
          </select>
        </label>
      </div>
      {hits.slice(start, start + 8).map((r) => (
        <div key={r.id} className="item">
          <div>
            <button className="matter" onClick={() => open(r.id)}>
              {r.title} →
            </button>
            <small>
              {r.steps.find((_, i) => !r.checks[i]) || "All steps complete"}
            </small>
          </div>
          <small>
            {r.checks.filter(Boolean).length} / {r.steps.length} complete
          </small>
        </div>
      ))}
      {!hits.length && (
        <p>
          {records.length
            ? "No matches. Try another status or search."
            : "Start in Ask and select “Save as matter” to keep your first question here."}
        </p>
      )}
      <div className="row">
        {start > 0 && (
          <button onClick={() => offset(start - 8)}>← Previous</button>
        )}
        {start + 8 < hits.length && (
          <button onClick={() => offset(start + 8)}>Next →</button>
        )}
      </div>
    </>
  );
}
function Evidence({ r }) {
  const [title, description, label, url] = topics[r.key];
  return (
    <>
      <h2>{title}</h2>
      {r.evidence?.key !== r.key && (
        <div className="subtle">
          Suggested topic from LiteLLM. Verify the match before relying on the
          source.
        </div>
      )}
      <p>{r.evidence?.reason || description}</p>
      {r.key === "lookup" && (
        <div className="source">
          <strong>
            {r.evidence.exact
              ? "Direct section lookup"
              : "Possible reading matches · verify context"}
          </strong>
          {r.evidence.ids.map((n) => (
            <p key={n}>
              <a
                className="link"
                href={sectionURL(n)}
                target="_blank"
                rel="noreferrer"
              >
                BNS §{n} · {heading(n)} ↗
              </a>
            </p>
          ))}
        </div>
      )}
      {label && (
        <div className="source">
          <a className="link" target="_blank" rel="noreferrer" href={url}>
            {label} ↗
          </a>
        </div>
      )}
      {["lookup", "theft"].includes(r.key) && (
        <details className="small">
          <summary>Which version applies?</summary>
          <p>
            NCRB’s BNS reference is a reading aid. The{" "}
            <a href={commencement} target="_blank" rel="noreferrer">
              commencement notification
            </a>{" "}
            set 1 July 2024 except section 106(2). Verify subsequent notices,
            amendments and transitional rules. This tool cannot resolve them.
          </p>
        </details>
      )}
      {["equality", "speech", "liberty"].includes(r.key) && (
        <small>
          Legislative Department edition dated 11 November 2025. Later changes
          and case law are outside this summary.
        </small>
      )}
      {["theft", "lookup"].includes(r.key) && (
        <p className="small">
          Reference only. This search does not establish whether an offence
          occurred, or confirm the applicable version, exceptions or penalties.
        </p>
      )}
      {r.answer && <p>{r.answer}</p>}
    </>
  );
}
export default function Guide({ cloud, local }) {
  const [page, setPage] = useState(0),
    [records, save] = useState([]),
    [id, select] = useState(null),
    [draft, edit] = useState(""),
    [response, reply] = useState(null),
    [busy, wait] = useState(false),
    [code, access] = useState(""),
    [notice, warn] = useState(""),
    [reset, clear] = useState(0);
  const seq = useRef(0);
  useEffect(() => {
    let timer;
    function renew() {
      clearTimeout(timer);
      timer = setTimeout(() => location.reload(), 1800000);
    }
    renew();
    window.addEventListener("pointerdown", renew);
    window.addEventListener("keydown", renew);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pointerdown", renew);
      window.removeEventListener("keydown", renew);
    };
  }, []);
  function go(i) {
    seq.current++;
    wait(false);
    setPage(i);
    select(null);
    window.scrollTo(0, 0);
  }
  function open(k) {
    go(2);
    select(k);
  }
  function patch(data) {
    save((prev) => prev.map((r) => (r.id === id ? { ...r, ...data } : r)));
  }
  const current = records.find((r) => r.id === id),
    active = records.filter((r) => !r.closed);
  async function ask(value) {
    const q = value.trim();
    if (!q || busy) return;
    const evidence = retrieve(q);
    let key = evidence.key;
    const ticket = ++seq.current;
    warn("");
    if (key === "other" && (local || (cloud && code.trim()))) {
      wait(true);
      try {
        const res = await fetch(local ? "/api/topic" : "/api/infer", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(local ? {} : { Authorization: "Bearer " + code.trim() }),
          },
          body: JSON.stringify({ question: q }),
          signal: AbortSignal.timeout(local ? 105000 : 58000),
        });
        const data = await res.json();
        if (ticket !== seq.current) return;
        if (!res.ok) throw Error();
        if (data.topic === "danger" || data.topic === "fraud") key = data.topic;
        else if (
          data.topic !== "other" &&
          confirm(
            "Possible topic: " +
              (data.topic === "schemes"
                ? "Government schemes"
                : topics[data.topic][0]) +
              ". Show this general reference?",
          )
        )
          key = data.topic;
      } catch {
        if (ticket !== seq.current) return;
        warn("Model unavailable. Showing built-in guidance only.");
      }
      wait(false);
    }
    if (key === "schemes") {
      go(1);
      edit("");
      reply(null);
      return;
    }
    reply({ ...prepare(q, key), evidence });
    edit("");
    window.scrollTo(0, 0);
  }
  function keep() {
    const k = crypto.randomUUID();
    save([{ ...response, id: k }, ...records]);
    reply(null);
    open(k);
  }
  const home = () => {
    go(0);
    reply(null);
    edit("");
    warn("");
  };
  return (
    <main>
      <aside>
        <button className="mast" onClick={home}>
          <Orbit />
          NyayaGPT
        </button>
        <nav>
          {["Ask", "Schemes", "My matters"].map((n, i) => (
            <button
              key={n}
              aria-current={page === i ? "page" : undefined}
              className={page === i ? "active" : ""}
              onClick={() => go(i)}
            >
              <svg
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth="1.6"
                fill="none"
                strokeLinejoin="round"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d={icons[i]} />
              </svg>
              {n}
              {i === 2 && <small>{active.length}</small>}
            </button>
          ))}
        </nav>
        <div className="recent">
          <span className="cap">Open matters</span>
          {active.slice(0, 4).map((r) => (
            <button key={r.id} onClick={() => open(r.id)}>
              {r.title}
            </button>
          ))}
          {!active.length && (
            <small style={{ display: "block", padding: "0 14px" }}>
              Your saved questions will appear here.
            </small>
          )}
        </div>
        <div className="bottom">
          <a className="link" href={help} target="_blank" rel="noreferrer">
            NALSA · 15100 ↗
          </a>
          <small>
            Session only
            <br />
            Clears on refresh or after 30 minutes idle
          </small>
        </div>
      </aside>
      <div className="view">
        <header>
          <span>
            {["Ask Nyaya", "Government schemes", "My matters"][page]} · India
          </span>
          <button
            onClick={() => {
              if (
                confirm(
                  "Clear this session, including all notes and checklists?",
                )
              ) {
                save([]);
                access("");
                clear(reset + 1);
                home();
              }
            }}
          >
            Clear session
          </button>
        </header>
        <div className="wide" hidden={page !== 1}>
          <Schemes key={reset} />
        </div>
        {page === 2 && (
          <div className="wide">
            {current ? (
              <>
                <div className="row spread">
                  <button className="link" onClick={() => go(2)}>
                    ← My matters
                  </button>
                  <button
                    className="outline"
                    onClick={() => {
                      patch({ closed: !current.closed });
                      go(2);
                    }}
                  >
                    {current.closed ? "Restore" : "Archive"} matter
                  </button>
                </div>
                <h2>{current.question}</h2>
                <Evidence r={current} />
                <h2>Preparation checklist</h2>
                <small>Personal reminders, not filing requirements</small>
                {current.steps.map((s, i) => (
                  <label className="task" key={s}>
                    <input
                      type="checkbox"
                      checked={current.checks[i]}
                      onChange={() =>
                        patch({
                          checks: current.checks.map((x, j) =>
                            j === i ? !x : x,
                          ),
                        })
                      }
                    />
                    <span>{s}</span>
                  </label>
                ))}
                <h2>Notes</h2>
                <textarea
                  className="entry subtle"
                  rows="4"
                  aria-label="Matter notes"
                  placeholder="Leave out names and IDs"
                  maxLength={3000}
                  value={current.notes}
                  onChange={(e) => patch({ notes: e.target.value })}
                />
              </>
            ) : (
              <Library records={records} open={open} />
            )}
          </div>
        )}
        {page === 0 && (
          <div className="center">
            {response ? (
              <section className="legal" aria-live="polite">
                <button className="link" onClick={home}>
                  ← New question
                </button>
                <div className="user">{response.question}</div>
                <Orbit />
                {notice && <p>{notice}</p>}
                <Evidence r={response} />
                {response.evidence?.incident && !response.answer && (
                  <>
                    <h3>Did you see it being taken?</h3>
                    <div className="row">
                      <button
                        className="outline"
                        onClick={() =>
                          reply({
                            ...response,
                            answer:
                              "You saw it being taken without permission. Dishonest intent still matters. Note what you actually observed and when.",
                          })
                        }
                      >
                        Yes, without permission
                      </button>
                      <button
                        className="link"
                        onClick={() =>
                          reply({
                            ...response,
                            answer:
                              "It is unclear how the item disappeared. Write down when you last had it and keep observations separate from guesses.",
                          })
                        }
                      >
                        I only know it’s missing
                      </button>
                    </div>
                  </>
                )}
                {response.key === "theft" && (
                  <p className="small">
                    This is a definition only. The incident date, location and
                    circumstances may change which law applies.
                  </p>
                )}
                <div className="line row">
                  <button className="action" onClick={keep}>
                    Save as matter →
                  </button>
                  <button
                    className="link"
                    onClick={() => {
                      edit(response.question);
                      reply(null);
                    }}
                  >
                    Edit question
                  </button>
                </div>
              </section>
            ) : (
              <>
                <Orbit />
                <h1>What happened?</h1>
                <p className="intro">
                  Ask about Indian law in your own words. I’ll show you the
                  sources.
                </p>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    ask(draft);
                  }}
                >
                  <textarea
                    className="entry"
                    rows={3}
                    maxLength={800}
                    placeholder="What’s on your mind?"
                    aria-label="Your question"
                    value={draft}
                    onChange={(e) => edit(e.target.value)}
                    onKeyDown={(e) => {
                      if (
                        e.key === "Enter" &&
                        !e.shiftKey &&
                        !e.nativeEvent.isComposing
                      ) {
                        e.preventDefault();
                        ask(draft);
                      }
                    }}
                  />
                  <div className="row spread">
                    <small>Leave out names, IDs and addresses.</small>
                    <button
                      className="action send"
                      disabled={busy || !draft.trim()}
                      aria-label="Ask Nyaya"
                    >
                      {busy ? "…" : "↑"}
                    </button>
                  </div>
                </form>
                <div className="suggest">
                  {[
                    "Someone took my phone",
                    "Explain Article 21",
                    "Find government schemes",
                  ].map((t) => (
                    <button key={t} onClick={() => ask(t)}>
                      {t}
                    </button>
                  ))}
                </div>
                <details className="small">
                  <summary>Coverage and privacy</summary>
                  <p>
                    For adults in India. This pilot covers Articles 14, 19 and
                    21, the definition in BNS §303, search across 358 BNS
                    section headings and indexed terms, emergency and cyber
                    fraud contacts, and five central schemes. It offers topic
                    summaries, not decisions about your case. Notes and matters
                    stay in this tab until refresh or 30 minutes of inactivity.
                  </p>
                  {local && (
                    <p>
                      Unmatched questions use Ollama through LiteLLM on this
                      computer.
                    </p>
                  )}
                  {cloud && (
                    <label>
                      Optional private pilot · Enter your access code to send
                      unmatched questions to Groq via LiteLLM for topic
                      selection. Remove personal details first.{" "}
                      <a
                        href="https://console.groq.com/docs/your-data"
                        target="_blank"
                        rel="noreferrer"
                      >
                        Data policy
                      </a>
                      <input
                        autoComplete="off"
                        type="password"
                        value={code}
                        onChange={(e) => access(e.target.value)}
                      />
                    </label>
                  )}
                </details>
              </>
            )}
          </div>
        )}
        <footer>
          General information only ·{" "}
          <a href={help} target="_blank" rel="noreferrer">
            Legal help 15100
          </a>{" "}
          · <a href="tel:112">Emergency 112</a>
        </footer>
      </div>
    </main>
  );
}
