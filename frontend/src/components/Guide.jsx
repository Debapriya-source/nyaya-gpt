"use client";
import { useState, useEffect, useRef } from "react";
import { appendTurn, greeting } from "../lib/chat.mjs";
import Schemes from "./Schemes";
import {
  retrieve,
  heading,
  sectionURL,
  commencement,
} from "../lib/retrieve.mjs";
import { topics, help } from "../lib/guide.mjs";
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
      [r.title, ...r.turns.map((t) => t.question), r.notes, ...r.steps]
        .join(" ")
        .toLowerCase()
        .includes(q.trim().toLowerCase()),
  );
  return (
    <>
      <h1>My matters</h1>
      <p>Each conversation has its own notes and checklist.</p>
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
            : "Start a chat in Ask to save a matter here."}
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
          Suggested topic from Groq. Verify the match before relying on the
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
function Turn({ r }) {
  return (
    <article className="legal turn">
      <div className="user">{r.question}</div>
      <div className="by">
        <Orbit /> NyayaGPT
      </div>
      {r.key === "hello" ? (
        <p>
          Hi! How can I help? Ask about Indian law or explore government
          schemes.
        </p>
      ) : r.key === "schemes" ? (
        <p>Open Schemes to search programmes and check eligibility.</p>
      ) : (
        <Evidence r={r} />
      )}
    </article>
  );
}
export default function Guide({
  cloud,
  initial,
  persist,
  account,
  idle,
  signedIn,
  error,
}) {
  const [page, setPage] = useState(0),
    [records, save] = useState(initial),
    [id, select] = useState(null),
    [chat, setChat] = useState(initial.find((r) => !r.closed)?.id),
    [draft, edit] = useState(""),
    [busy, wait] = useState(false),
    [code, access] = useState(""),
    [notice, warn] = useState(""),
    [reset, clear] = useState(0);
  const questionInput = useRef(null);
  const seq = useRef(0);
  useEffect(() => {
    let timer;
    function renew() {
      clearTimeout(timer);
      timer = setTimeout(() => {
        sessionStorage.removeItem("nyaya.guest.v1");
        idle();
      }, 1800000);
    }
    renew();
    window.addEventListener("pointerdown", renew);
    window.addEventListener("keydown", renew);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pointerdown", renew);
      window.removeEventListener("keydown", renew);
    };
  }, [idle]);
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
  const current = records.find((r) => r.id === id);
  const thread = records.find((r) => r.id === chat && !r.closed);
  const active = records.filter((r) => !r.closed);
  const tail = useRef(null);
  useEffect(() => {
    if (page === 0 && thread)
      tail.current?.scrollIntoView({ block: "nearest" });
  }, [thread, page]);
  function store(record) {
    const changed = { ...record };
    const next = [changed, ...records.filter((r) => r.id !== record.id)];
    save(next);
    persist(next, changed);
  }
  function patch(data) {
    store({ ...current, ...data });
  }
  function rename(record) {
    const title = prompt("Matter name", record.title)?.trim();
    if (title) store({ ...record, title: title.slice(0, 100), renamed: true });
  }
  function append(turn) {
    const k = thread?.id || crypto.randomUUID();
    store(appendTurn(thread, turn, k));
    setChat(k);
    edit("");
    questionInput.current?.focus();
  }
  async function ask(value) {
    const q = value.trim();
    if (!q || busy) return;
    if (greeting(q)) {
      warn("");
      append({ key: "hello", question: q });
      return;
    }
    const evidence = retrieve(q);
    let key = evidence.key;
    const ticket = ++seq.current;
    warn("");
    if (key === "other" && cloud && code.trim()) {
      wait(true);
      try {
        const res = await fetch("/api/topic", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer " + code.trim(),
          },
          body: JSON.stringify({ question: q }),
          signal: AbortSignal.timeout(14000),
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
        warn("Cloud lookup unavailable. Showing local guidance only.");
      }
      wait(false);
    }
    append({ question: q, key, evidence });
    if (key === "schemes") go(1);
  }
  const home = () => {
    setChat(null);
    go(0);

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
              Your chats will appear here.
            </small>
          )}
        </div>
        <div className="bottom">
          <a className="link" href={help} target="_blank" rel="noreferrer">
            NALSA · 15100 ↗
          </a>
          <small>
            {signedIn
              ? "Matters saved to account"
              : "Guest · Saved in this tab for 30 minutes after activity"}
          </small>
        </div>
      </aside>
      <div className="view">
        <header>
          <span>
            {["Ask Nyaya", "Government schemes", "My matters"][page]} · India
          </span>
          {account}
          {!signedIn && (
            <button
              onClick={() => {
                if (
                  confirm(
                    "Delete guest chats, notes and checklists from this tab?",
                  )
                ) {
                  save([]);
                  persist([]);
                  access("");
                  clear(reset + 1);
                  home();
                }
              }}
            >
              Clear session
            </button>
          )}
        </header>
        {error && <p role="alert">{error}</p>}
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
                <h2>{current.title}</h2>
                <div className="row">
                  {!current.closed && (
                    <button
                      className="action"
                      onClick={() => {
                        setChat(current.id);
                        edit("");
                        warn("");
                        go(0);
                      }}
                    >
                      Continue chat
                    </button>
                  )}
                  <button className="link" onClick={() => rename(current)}>
                    Rename
                  </button>
                  <button
                    className="link"
                    onClick={() => {
                      if (confirm("Delete this chat and its notes?")) {
                        const next = records.filter((r) => r.id !== id);
                        save(next);
                        persist(next, null, id);
                        go(2);
                      }
                    }}
                  >
                    Delete
                  </button>
                </div>
                <details>
                  <summary>Conversation ({current.turns.length})</summary>
                  {current.turns.map((r, i) => (
                    <Turn key={i} r={r} />
                  ))}
                </details>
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
          <div className={thread ? "center chatting" : "center"}>
            {thread ? (
              <>
                <div className="chatbar">
                  <strong>{thread.title}</strong>
                  <button className="link" onClick={() => rename(thread)}>
                    Rename
                  </button>
                  <button className="link" onClick={() => open(thread.id)}>
                    Notes
                  </button>
                  <button className="action" onClick={home}>
                    New chat
                  </button>
                </div>
                <div role="log" aria-label="Conversation">
                  {thread.turns.map((r, i) => (
                    <Turn key={i} r={r} />
                  ))}
                </div>
                {thread.turns.at(-1).evidence?.incident &&
                  !thread.turns.at(-1).answer && (
                    <div>
                      <p>Did you see it being taken?</p>
                      {[
                        "Yes, without permission",
                        "I only know it’s missing",
                      ].map((a, i) => (
                        <button
                          className="outline"
                          key={a}
                          onClick={() =>
                            store({
                              ...thread,
                              turns: [
                                ...thread.turns.slice(0, -1),
                                {
                                  ...thread.turns.at(-1),
                                  answer:
                                    a +
                                    " — " +
                                    (i
                                      ? "Note when you last had it and separate observations from guesses."
                                      : "Dishonest intent still matters. Note what you actually observed and when."),
                                },
                              ],
                            })
                          }
                        >
                          {a}
                        </button>
                      ))}
                    </div>
                  )}
                {notice && <p role="status">{notice}</p>}
                <div ref={tail} />
              </>
            ) : (
              <>
                <Orbit />
                <h1>What happened?</h1>
                <p className="intro">
                  Ask about Indian law in your own words. I’ll show you the
                  sources.
                </p>
              </>
            )}
            <small className="chatInfo">
              {signedIn
                ? "Chats autosave to your account"
                : "Guest chats autosave in this tab · 30 min idle limit"}{" "}
              · Each question is searched separately.
            </small>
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
                placeholder={
                  thread ? "Ask another question…" : "What’s on your mind?"
                }
                ref={questionInput}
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
            {!thread && (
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
            )}
            <details className="small">
              <summary>Coverage and privacy</summary>
              <p>
                For adults in India. This pilot covers Articles 14, 19 and 21,
                the definition in BNS §303, search across 358 BNS section
                headings and indexed terms, emergency and cyber fraud contacts,
                and five central schemes. It offers topic summaries. Signed-in
                chats and notes are stored in Supabase until you delete them.
                Guest chats stay in this tab until cleared, closed or idle for
                30 minutes.
              </p>
              {cloud && (
                <label>
                  Optional private pilot · Enter your access code to send
                  unmatched questions to Groq for topic selection. Remove
                  personal details first.{" "}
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
