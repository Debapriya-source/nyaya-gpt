"use client";
import LogoMark, { Wordmark } from "./Logo";
import LogoLoader from "./LogoLoader";
import { useState, useEffect, useRef } from "react";
import { flushSync } from "react-dom";
import { appendTurn, greeting, stripDisclaimer } from "../lib/chat.mjs";
import { redactPII } from "../lib/redact.mjs";
import { prepareImageForChat, IMAGE_PRIVACY_ACK_KEY } from "../lib/image-upload.mjs";
import Schemes from "./Schemes";
import ChatSchemes from "./ChatSchemes";
import { classifySchemeIntent } from "../lib/scheme-finder.mjs";
import { ageFromDob } from "../lib/scheme-eligibility.mjs";
import Checklist from "./Checklist";
import {
  fallbackPreparation,
  isLocalOnly,
  mergePreparation,
  needsPreparation,
  preparationPayload,
} from "../lib/prepare.mjs";
import FeedbackDialog, { FeedbackButton } from "./Feedback";
import { historyFromTurns, fitAnswerPayload } from "../lib/memory.mjs";
import {
  applyAutomaticTitle,
  needsAutomaticTitle,
  titleConversation,
  titleTurns,
} from "../lib/titles.mjs";
import { SCHEME_QUESTIONS, schemeChatRecord } from "../lib/scheme-chat.mjs";
import {
  retrieve,
  heading,
  sectionURL,
  commencement,
} from "../lib/retrieve.mjs";
import { topics, help } from "../lib/guide.mjs";
import { parseMarkdown } from "../lib/markdown.mjs";
const icons = [
  "M4 4h16v13H9l-5 4z M8 9h8M8 12h5",
  "M3 9h18L12 3zM5 12v6m7-6v6m7-6v6M3 21h18",
  "M3 6h7l2 3h9v11H3zM3 6V4h7l2 2h7v3",
];
function Library({ records, open }) {
  const [q, search] = useState(""),
    [filter, set] = useState("Open"),
    [start, offset] = useState(0);
  const hits = records.filter(
    (r) =>
      (filter === "All" || (filter === "Archived") === r.closed) &&
      [r.title, ...r.turns.map((t) => t.question), r.notes, ...(r.summary || []), ...r.steps]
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
  if (r.generated)
    return (
      <>
        <p className="small subtle">
          AI-generated from BNS text — verify before relying on it
        </p>
        <p className="generated">{r.generated.answer}</p>
        <div className="source">
          <strong>Cited sections</strong>
          {r.generated.citations.map((c) => (
            <details className="small" key={c.id}>
              <summary>
                BNS §{c.id} · {c.title}
              </summary>
              <p className="excerpt">{c.excerpt}</p>
              <a
                className="link"
                href={c.url}
                target="_blank"
                rel="noreferrer"
              >
                Read the full section on NCRB ↗
              </a>
            </details>
          ))}
        </div>
        <p className="small">
          General information only, not legal advice. This answer does not
          confirm the applicable version, exceptions or penalties.
        </p>
      </>
    );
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
function Inline({ parts }) {
  return parts.map((p, i) =>
    p.bold ? <strong key={i}>{p.text}</strong> : <span key={i}>{p.text}</span>,
  );
}
function Markdown({ text }) {
  return parseMarkdown(text).map((b, i) =>
    b.type === "list" ? (
      b.ordered ? (
        <ol key={i}>
          {b.items.map((item, j) => (
            <li key={j}>
              <Inline parts={item} />
            </li>
          ))}
        </ol>
      ) : (
        <ul key={i}>
          {b.items.map((item, j) => (
            <li key={j}>
              <Inline parts={item} />
            </li>
          ))}
        </ul>
      )
    ) : (
      <p key={i}>
        {b.lines.map((parts, j) => (
          <span key={j}>
            {j > 0 && <br />}
            <Inline parts={parts} />
          </span>
        ))}
      </p>
    ),
  );
}
const citeLabel = (c) =>
  c.label ||
  (c.act === "CONST"
    ? "Constitution Art. " + c.number
    : c.act
      ? c.act + " §" + c.number
      : "BNS §" + c.id);
function Thinking({ text, live, ms }) {
  // Open while the model is thinking; collapsed once the answer starts.
  // The reader can still expand or collapse it by clicking.
  const [open, setOpen] = useState(Boolean(live));
  const wasLive = useRef(Boolean(live));
  const beforeToggle = useRef(null);
  useEffect(() => {
    if (wasLive.current && !live) setOpen(false);
    wasLive.current = Boolean(live);
  }, [live]);
  if (!text) return null;
  return (
    <details
      className="thinking"
      open={open}
      onToggle={(e) => {
        const details = e.currentTarget;
        setOpen(details.open);
        const wasAtBottom = beforeToggle.current;
        beforeToggle.current = null;
        const box = details.closest(".chatScroll");
        if (box && details.open && wasAtBottom) {
          box.scrollTop = box.scrollHeight;
        }
      }}
    >
      <summary
        onClick={(e) => {
          // Remember the position before the panel grows; the toggle event fires later.
          const details = e.currentTarget.parentElement;
          const box = details.closest(".chatScroll");
          beforeToggle.current =
            box && !details.open
              ? box.scrollHeight - box.scrollTop - box.clientHeight < 80
              : null;
        }}
      >
        {live
          ? "Thinking…"
          : "Thought for " + Math.max(1, Math.round((ms || 0) / 1000)) + "s"}
      </summary>
      <p>{text}</p>
    </details>
  );
}
function Citations({ citations }) {
  if (!citations?.length) return null;
  return (
    <details className="citations">
      <summary>Cited provisions ({citations.length})</summary>
      {citations.map((c) => (
        <details className="small" key={c.id}>
          <summary>
            {citeLabel(c)} · {c.title}
          </summary>
          <p className="excerpt">{c.excerpt}</p>
          <a className="link" href={c.url} target="_blank" rel="noreferrer">
            {c.url?.includes("indiacode.gov.in") || c.url?.includes("indiacode.nic.in")
              ? "Read on India Code ↗"
              : "Read the official source ↗"}
          </a>
        </details>
      ))}
    </details>
  );
}
function BotBubble({ children }) {
  return (
    <div className="botRow">
      <div className="avatar" aria-hidden="true">
        <LogoMark small />
      </div>
      <div className="bot">
        {children}
      </div>
    </div>
  );
}
function PendingTurn({ p }) {
  return (
    <article className="turn chatTurn" aria-live="polite">
      <div className="userRow">
        <div className="user">{p.question}</div>
      </div>
      <BotBubble>
        <Thinking text={p.reasoning} live={!p.answer} ms={p.reasoningMs} />
        {!p.answer && !p.reasoning && (
          <div className="typing" aria-label="NyayaGPT is typing">
            <LogoLoader size={28} />
          </div>
        )}
        {p.answer && (
          <div className="generated">
            <Markdown text={stripDisclaimer(p.answer)} />
          </div>
        )}
      </BotBubble>
    </article>
  );
}
function Turn({ r, onAskScheme, onSeeSchemes, disabled }) {
  return (
    <article className="turn chatTurn">
      <div className="userRow">
        <div className="user">{r.question}</div>
      </div>
      <BotBubble>
      {r.generated ? (
        <>
          <Thinking text={r.generated.reasoning} ms={r.generated.reasoningMs} />
          <p className="small subtle aiLabel">
{r.generated.generalGuidance
              ? "General guidance — verify with official sources or legal aid"
              : r.generated.schemeMatches?.kind === "direct"
                ? "AI-generated — verify before relying on it"
                : "AI-generated from legal text — verify before relying on it"}
          </p>
          <div className="generated">
            <Markdown text={stripDisclaimer(r.generated.answer)} />
          </div>
          {r.generated.note && <p className="small">{r.generated.note}</p>}
          {r.generated.redacted && redactPII(r.question || "").redacted && (
            <p className="small privacyNote">
              Personal details like phone numbers were hidden before sending to
              the AI.
            </p>
          )}
          <Citations citations={r.generated.citations} />
          <p className="small">
            General information only, not legal advice.
          </p>
        </>
      ) : r.key === "hello" ? (
        <p>
          Hi! How can I help? Ask about Indian law or explore government
          schemes.
        </p>
      ) : r.key === "schemes" && r.schemeMatches ? (
        <p>The AI answer is unavailable right now, but these schemes match your question.</p>
      ) : r.key === "schemes" ? (
        <p>Open Schemes to search programmes and check eligibility.</p>
      ) : (
        <Evidence r={r} />
      )}
      </BotBubble>
      {(r.schemeMatches || r.generated?.schemeMatches) && (
        <ChatSchemes
          data={r.schemeMatches || r.generated.schemeMatches}
          onAsk={onAskScheme}
          onSeeAll={onSeeSchemes}
          disabled={disabled}
        />
      )}
    </article>
  );
}
function clientStreamError(error, kind) {
  if (error?.name === "TimeoutError" || error?.name === "AbortError") return error;
  if (
    kind === "network" &&
    (error instanceof TypeError ||
      error?.name === "TypeError" ||
      error?.name === "NetworkError" ||
      /load failed|failed to fetch|networkerror|network request failed|connection/i.test(error?.message || ""))
  ) {
    return { name: error?.name || "Error", answerFailure: "network" };
  }
  return error;
}

export default function Guide({
  cloud,
  answers,
  initial,
  persist,
  account,
  idle,
  signedIn,
  getAccessToken,
  profileHint,
  userEmail,
  feedbackRequest,
  error,
  onAddMemories,
}) {
  const [page, setPage] = useState(0),
    [records, save] = useState(initial),
    [id, select] = useState(null),
    [chat, setChat] = useState(initial.find((r) => !r.closed)?.id),
    [draft, edit] = useState(""),
    [busy, wait] = useState(false),
    [code, access] = useState(""),
    [notice, warn] = useState(""),
    [attachedImage, setAttachedImage] = useState(null),
    [imageBusy, setImageBusy] = useState(false),
    [imagePrivacyOpen, setImagePrivacyOpen] = useState(false),
    [reset, clear] = useState(0),
    [dialog, setDialog] = useState(null),
    [pending, setPending] = useState(null),
    [name, setName] = useState("");
  const [feedback, setFeedback] = useState(null);
  const [schemePrefill, setSchemePrefill] = useState(null);
  const [seenFeedback, setSeenFeedback] = useState(feedbackRequest);
  if (feedbackRequest !== seenFeedback) {
    setSeenFeedback(feedbackRequest);
    if (feedbackRequest) setFeedback({ returnFocus: feedbackRequest.returnFocus || null });
  }
  // Track the actually visible viewport (iPhone Safari's bottom bar, keyboard)
  // so the chat column and its composer never sit behind browser UI.
  useEffect(() => {
    const vv = window.visualViewport;
    const root = document.documentElement;
    const update = () => {
      const h = vv ? vv.height : window.innerHeight;
      if (h > 0) root.style.setProperty("--app-height", Math.round(h) + "px");
      // Keep the page itself from being scrolled away when the keyboard opens.
      if (vv && vv.offsetTop > 0 && window.scrollY !== 0) window.scrollTo(0, 0);
    };
    update();
    vv?.addEventListener("resize", update);
    vv?.addEventListener("scroll", update);
    window.addEventListener("resize", update);
    window.addEventListener("orientationchange", update);
    return () => {
      vv?.removeEventListener("resize", update);
      vv?.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
      window.removeEventListener("orientationchange", update);
    };
  }, []);
  const questionInput = useRef(null);
  const imageInputRef = useRef(null);
  const modal = useRef(null);
  useEffect(() => {
    if (dialog && !modal.current?.open) modal.current?.showModal();
  }, [dialog]);
  const seq = useRef(0);
  const recordsRef = useRef(initial);
  const prepJobs = useRef(new Map());
  const titleJobs = useRef(new Map());
  const [preparing, setPreparing] = useState([]);

  function commit(next) {
    recordsRef.current = next;
    save(next);
  }
  function cancelPreparation(k) {
    const job = prepJobs.current.get(k);
    if (job) job.abort();
    prepJobs.current.delete(k);
    setPreparing((list) => (list.includes(k) ? list.filter((x) => x !== k) : list));
  }
  function updateRecord(k, fn) {
    const list = recordsRef.current;
    const found = list.find((r) => r.id === k);
    if (!found) return;
    const changed = fn(found);
    if (!changed || changed === found) return;
    const next = list.map((r) => (r.id === k ? changed : r));
    commit(next);
    persist(next, changed);
  }
  async function generatePreparation(record, { refreshTitle = false } = {}) {
    const k = record.id;
    const currentRecord = recordsRef.current.find((r) => r.id === k) || record;
    cancelPreparation(k);
    const payload = preparationPayload(currentRecord);
    const wantsTitle =
      needsAutomaticTitle(currentRecord, { refresh: refreshTitle }) && !titleJobs.current.has(k);
    const titleCount = titleTurns(currentRecord).length;
    if (wantsTitle) {
      payload.includeTitle = true;
      payload.titleConversation = titleConversation(currentRecord);
      const size = () => new TextEncoder().encode(JSON.stringify(payload)).byteLength;
      while (size() > 24000 && payload.turns.length > 1) payload.turns.shift();
      while (size() > 24000 && payload.removed.length) payload.removed.shift();
      while (size() > 24000 && payload.existing.length) payload.existing.shift();
      while (size() > 24000 && payload.titleConversation.length > 1) payload.titleConversation.pop();
    }
    if (!payload.turns.length) {
      updateRecord(k, fallbackPreparation);
      return;
    }
    const controller = new AbortController();
    prepJobs.current.set(k, controller);
    setPreparing((list) => (list.includes(k) ? list : [...list, k]));
    let data = null;
    let generatedTitle = null;
    try {
      const res = await fetch("/api/prepare", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(code.trim() ? { Authorization: "Bearer " + code.trim() } : {}),
        },
        body: JSON.stringify({ ...payload, ...(onAddMemories ? { extractMemory: true } : {}) }),
        signal: AbortSignal.any
          ? AbortSignal.any([controller.signal, AbortSignal.timeout(28000)])
          : controller.signal,
      });
      if (res.ok) {
        const body = await res.json();
        if (!body.fallback) data = body;
        if (wantsTitle && typeof body.title === "string") generatedTitle = body.title;
        if (onAddMemories && Array.isArray(body.memories) && body.memories.length) onAddMemories(body.memories);
      }
    } catch {}
    if (prepJobs.current.get(k) !== controller) return;
    prepJobs.current.delete(k);
    setPreparing((list) => list.filter((x) => x !== k));
    updateRecord(k, (r) => {
      const prepared = data ? mergePreparation(r, data) : fallbackPreparation(r);
      return generatedTitle ? applyAutomaticTitle(prepared, generatedTitle, titleCount) : prepared;
    });
  }

  // Existing matters with the original question as their title are backfilled
  // one at a time, without changing their checklists or notes.
  useEffect(() => {
    if (!answers) return;
    const jobs = titleJobs.current;
    let stopped = false;
    const initialIds = recordsRef.current
      .filter((r) => needsAutomaticTitle(r))
      .map((r) => r.id);
    const timer = setTimeout(async () => {
      for (const k of initialIds) {
        if (stopped) break;
        const record = recordsRef.current.find((r) => r.id === k);
        if (!record || !needsAutomaticTitle(record) || prepJobs.current.has(k) || jobs.has(k)) continue;
        const conversation = titleConversation(record);
        if (!conversation.length) continue;
        const controller = new AbortController();
        jobs.set(k, controller);
        try {
          const res = await fetch("/api/prepare", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              ...(code.trim() ? { Authorization: "Bearer " + code.trim() } : {}),
            },
            body: JSON.stringify({
              key: record.key || "other",
              turns: conversation,
              titleOnly: true,
            }),
            signal: AbortSignal.any
              ? AbortSignal.any([controller.signal, AbortSignal.timeout(18000)])
              : controller.signal,
          });
          if (res.status === 429) break;
          if (res.ok) {
            const body = await res.json();
            if (!stopped && !controller.signal.aborted && typeof body.title === "string") {
              updateRecord(k, (r) => applyAutomaticTitle(r, body.title, titleTurns(record).length));
            }
          }
        } catch {
          // Keep the existing title; the next turn or next load tries again.
        } finally {
          if (jobs.get(k) === controller) jobs.delete(k);
        }
      }
    }, 0);
    return () => {
      stopped = true;
      clearTimeout(timer);
      for (const controller of jobs.values()) controller.abort();
      jobs.clear();
    };
    // Run once when this account's saved matters are loaded.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    const jobs = prepJobs.current;
    return () => {
      for (const job of jobs.values()) job.abort();
      jobs.clear();
    };
  }, []);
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
  const logBox = useRef(null);
  const stick = useRef(true);
  useEffect(() => {
    if (page !== 0 || !(thread || pending) || !stick.current) return;
    const box = logBox.current;
    if (box) box.scrollTop = box.scrollHeight;
    else tail.current?.scrollIntoView?.({ block: "end" });
  }, [thread, page, pending]);
  function store(record) {
    const changed = { ...record };
    const next = [changed, ...recordsRef.current.filter((r) => r.id !== record.id)];
    commit(next);
    persist(next, changed);
  }
  function patch(data) {
    const found = recordsRef.current.find((r) => r.id === current?.id) || current;
    store({ ...found, ...data });
  }
  function rename(record) {
    setName(record.title);
    setDialog({ kind: "rename", record });
  }
  function remove(target) {
    cancelPreparation(target);
    titleJobs.current.get(target)?.abort();
    titleJobs.current.delete(target);
    const next = recordsRef.current.filter((r) => r.id !== target);
    commit(next);
    persist(next, null, target);
    if (chat === target) setChat(null);
    go(2);
  }
  function clearSession() {
    seq.current++;
    for (const k of [...prepJobs.current.keys()]) cancelPreparation(k);
    for (const controller of titleJobs.current.values()) controller.abort();
    titleJobs.current.clear();
    commit([]);
    persist([]);
    access("");
    clear(reset + 1);
    setSchemePrefill(null);
    home();
  }
  function append(turn, options = {}) {
    const k = thread?.id || crypto.randomUUID();
    const latest = thread
      ? recordsRef.current.find((r) => r.id === thread.id)
      : undefined;
    if (thread && !latest) return;
    const record = appendTurn(latest, turn, k);
    store(record);
    setChat(k);
    edit((d) => (d.trim() === turn.question ? "" : d));
    questionInput.current?.focus();
    if (turn.key === "hello" || !answers) return;
    cancelPreparation(k);
    if (turn.key === "danger" || turn.key === "fraud") {
      updateRecord(k, fallbackPreparation);
    } else if (turn.key === "schemes" || record.scheme) {
      // Schemes open the separate schemes page; no preparation needed.
    } else if (options.skipPreparation) {
      updateRecord(k, fallbackPreparation);
    } else {
      void generatePreparation(record, { refreshTitle: true });
    }
  }
  async function ask(value) {
    const q = value.trim();
    if (!q || busy) return;
    const currentImage = attachedImage;
    if (currentImage) setAttachedImage(null);
    stick.current = true;
    if (greeting(q)) {
      warn("");
      append({ key: "hello", question: q });
      return;
    }
    const evidence = retrieve(q);
    let key = thread?.scheme && !["danger", "fraud"].includes(evidence.key) ? "schemes" : evidence.key;
    const ticket = ++seq.current;
    warn("");
    // Clear the composer straight away; it is restored if nothing gets answered.
    edit("");
    let generated = null;
    let schemeMatches = null;
    const finder = !thread?.scheme ? classifySchemeIntent(q) : { triggered: false };
    if (finder.kind === "direct" && !["danger", "fraud"].includes(key) &&
        (key === "schemes" || !/\b(?:fir|police|court|legal|laws?|rights?|bail|arrest\w*|theft|stolen|divorce|harassment|complaint|sections?|act|bns|bnss|bsa|ipc|crpc|dispute|evict\w*|landlord|tenant|terminated|dismissed|denied|rejected)\b/i.test(q)))
      key = "schemes";
    let failedRequest = false;
    let acceptedRequest = false;
    let rateLimited = false;
    // When answers are enabled, the server's multi-act retrieval decides.
    // The access code is optional here: guests never type one. Danger and
    // fraud keep their local safety templates and are not sent.
    // Danger stays local: only fetch free catalog matches for relevant support.
    if (answers && key === "danger" && finder.triggered) {
      try {
        const token = signedIn && getAccessToken ? await getAccessToken() : null;
        const res = await fetch("/api/answer", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(code.trim() ? { Authorization: "Bearer " + code.trim() } : {}),
            ...(token ? { "X-Supabase-Authorization": "Bearer " + token } : {}),
          },
          body: JSON.stringify({ question: redactPII(q).text, dryRun: true }),
          signal: AbortSignal.timeout(5000),
        });
        if (res.ok) schemeMatches = (await res.json()).schemeMatches || null;
      } catch {}
      if (ticket !== seq.current) return;
    }
    if (answers && !["danger", "fraud"].includes(key)) {
      wait(true);
      const live = {
        question: q,
        answer: "",
        shown: "",
        reasoning: "",
        citations: [],
        started: Date.now(),
      };
      // Providers often deliver the whole reply in a burst. Reveal it
      // progressively (fast, a few frames) so the reply visibly types.
      let frame = 0;
      let waiters = [];
      // Groq often finishes reasoning within a few milliseconds. Keep the
      // thinking panel visible long enough to read before revealing the answer.
      let holding = false;
      let holdPromise = null;
      let active = true;
      let showFinalAtOnce = false;
      const animate =
        typeof requestAnimationFrame === "function" &&
        !(typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches);
      const publish = () => setPending({ ...live, answer: live.shown });
      const step = () => {
        frame = 0;
        if (ticket !== seq.current) {
          const stale = waiters;
          waiters = [];
          stale.forEach((w) => w());
          return;
        }
        const behind = live.answer.length - live.shown.length;
        if (behind > 0) {
          // Catch up faster when far behind, so the reveal never lags by more than ~0.5s.
          const n = Math.max(2, Math.ceil(behind / 12));
          live.shown = live.answer.slice(0, live.shown.length + n);
        }
        publish();
        if (live.shown.length < live.answer.length) frame = requestAnimationFrame(step);
        else {
          const done = waiters;
          waiters = [];
          done.forEach((w) => w());
        }
      };
      const kick = () => {
        if (holding) return;
        if (!animate) {
          live.shown = live.answer;
          publish();
        } else if (!frame) frame = requestAnimationFrame(step);
      };
      live.reveal = () =>
        new Promise((resolve) => {
          if (!animate || live.shown.length >= live.answer.length) return resolve();
          waiters.push(resolve);
          kick();
        });
      setPending(live);
      try {
        // Conversational memory: only signed-in users send earlier turns, with their session token.
        let history = [];
        let userToken = null;
        if (signedIn && getAccessToken) {
          history = historyFromTurns(
            (thread?.turns || []).filter((t) => !greeting(t.question)),
          );
          if (history.length || finder.triggered || /^(?:and\s+)?(?:what|how) about\b/i.test(q)) {
            try {
              userToken = await getAccessToken();
            } catch {}
          }
        }
        let res;
        try {
            res = await fetch("/api/answer", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                ...(code.trim() ? { Authorization: "Bearer " + code.trim() } : {}),
                ...(userToken ? { "X-Supabase-Authorization": "Bearer " + userToken } : {}),
              },
              body: fitAnswerPayload({
                question: q,
                ...(history.length ? { history } : {}),
                ...(thread?.scheme?.id
                  ? { scheme: { id: thread.scheme.id, profile: thread.scheme.profile || {} } }
                  : {}),
              }),
              signal: AbortSignal.timeout(thread?.scheme ? 55000 : 28000),
            });
        } catch (error) {
          throw clientStreamError(error, "network");
        }
        acceptedRequest = res.ok;
        if (ticket !== seq.current) return;
        if (res.status === 403) {
          failedRequest = true;
          warn(
            code.trim()
              ? "Access code not accepted. Showing local guidance only."
              : "AI answer unavailable. Showing local guidance only.",
          );
        } else if (res.status === 429) {
          rateLimited = true;
          failedRequest = true;
          warn("Too many questions in a short time. Showing local guidance only.");
        } else if (!res.body) {
          throw Error();
        } else {
          const reader = res.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          let finished = null;
          let refused = false;
          let failed = !res.ok;
          let fallbackReason = "";
          const handle = (event) => {
            if (!event || typeof event !== "object") throw new SyntaxError("Invalid answer event");
            if (event.type === "meta") {
              live.citations = event.citations || [];
              if (event.schemeMatches) schemeMatches = event.schemeMatches;
              if (event.redacted) live.redacted = true;
            }
            else if (event.type === "reasoning") {
              live.reasoning += event.text || "";
              if (live.reasoning && !holdPromise && !live.answer) {
                holding = true;
                holdPromise = new Promise((resolve) => {
                  setTimeout(() => {
                    holding = false;
                    if (active && ticket === seq.current && live.answer) {
                      if (showFinalAtOnce) {
                        live.shown = live.answer;
                        publish();
                      } else kick();
                    }
                    resolve();
                  }, 700);
                });
              }
            }
            else if (event.type === "token") {
              live.answer += event.text || "";
              kick();
            }
            else if (event.type === "reset") {
              live.answer = "";
              live.shown = "";
              live.reasoning = "";
            }
            else if (event.type === "done") {
              finished = event;
              if (event.schemeMatches) schemeMatches = event.schemeMatches;
            }
            else if (event.type === "refuse") refused = true;
            else if (event.type === "fallback") {
                  if (event.message) warn(event.message);
              failed = true;
              fallbackReason = event.reason || "";
            }
            if (event.type !== "token") publish();
          };
          try {
            for (;;) {
              let chunk;
              try {
                chunk = await reader.read();
              } catch (error) {
                throw clientStreamError(error, "network");
              }
              const { done, value } = chunk;
              if (done) break;
              buffer += decoder.decode(value, { stream: true });
              const lines = buffer.split("\n");
              buffer = lines.pop();
              for (const l of lines) if (l.trim()) handle(JSON.parse(l));
              if (ticket !== seq.current) return;
            }
            buffer += decoder.decode();
            if (buffer.trim()) handle(JSON.parse(buffer));
          } catch (error) {
            // A completed answer remains valid if the connection drops afterwards.
            if (!(finished && typeof finished.answer === "string" && finished.answer.trim()))
              throw error;
          }
          if (finished && typeof finished.answer === "string") {
            const clean = stripDisclaimer(finished.answer);
            // Keep what was streamed if it matches; otherwise show the final text.
            if (stripDisclaimer(live.answer).trim() !== clean.trim()) {
              live.answer = clean;
              if (holding) {
                live.shown = "";
                showFinalAtOnce = true;
              } else live.shown = clean;
            } else live.answer = stripDisclaimer(live.answer);
            live.reasoningMs = finished.reasoningMs || Date.now() - live.started;
            generated = {
              answer: clean,
              citations: Array.isArray(finished.citations) ? finished.citations : [],
              reasoning: live.reasoning,
              reasoningMs: live.reasoningMs,
              ...((finished.redacted || live.redacted) && { redacted: true }),
              ...(finished.generalGuidance ? { generalGuidance: true } : {}),
              ...(schemeMatches ? { schemeMatches } : {}),
            };
          }
          else if (!refused && (failed || live.answer || !finished)) {
            failedRequest = true;
            if (fallbackReason === "timeout")
              warn("The answer took too long to arrive. Showing local guidance only. Please try again.");
            else if (!failed)
              warn("The connection was interrupted before the answer finished. Showing local guidance only. Please check your connection and try again.");
            else warn("AI answer unavailable. Showing local guidance only.");
          }
        }
      } catch (error) {
        if (ticket !== seq.current) return;
        failedRequest = true;
        if (error?.name === "TimeoutError")
          warn("The answer took too long to arrive. Showing local guidance only. Please try again.");
        else if (error?.answerFailure === "network")
          warn("The connection was interrupted before the answer finished. Showing local guidance only. Please check your connection and try again.");
        else warn("AI answer unavailable. Showing local guidance only.");
      }
      // Let the progressive reveal finish so the end of the reply is not skipped.
      if (generated && holdPromise) await holdPromise;
      if (generated && live.reveal) await live.reveal();
      active = false;
      if (ticket !== seq.current) return;
      setPending(null);
      wait(false);
    }
    if (!generated && key === "other" && cloud && code.trim() && !finder.triggered) {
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
    append(
      {
        question: q,
        key,
        evidence,
        ...(generated && { generated }),
        ...(!generated && schemeMatches ? { schemeMatches } : {}),
      },
      { skipPreparation: rateLimited },
    );
    // The question is already in the conversation once the server accepts it.
    // Restore the draft only when the request itself could not be sent or was rejected.
    if (failedRequest && !generated && !acceptedRequest) edit((d) => d || q);
    else if (generated) edit((d) => (d.trim() === q ? "" : d));
    if (key === "schemes" && !thread?.scheme && !answers) go(1);
  }
  function askAboutScheme(scheme, formProfile) {
    if (!scheme?.id) return;
    const k = crypto.randomUUID();
    // Prefer what the user entered on the Schemes page; fall back to the saved profile.
    const savedAge = profileHint?.date_of_birth ? ageFromDob(profileHint.date_of_birth) : null;
    const profile = {
      age: formProfile?.age !== undefined && formProfile.age !== "" ? formProfile.age : savedAge ?? "",
      state: formProfile?.state || profileHint?.state || "",
      gender:
        formProfile?.gender ||
        (profileHint?.gender && profileHint.gender !== "prefer_not_to_say" ? profileHint.gender : ""),
    };
    seq.current++;
    wait(false);
    setPending(null);
    store(schemeChatRecord(scheme, profile, k));
    stick.current = true;
    flushSync(() => {
      setChat(k);
      edit("");
      warn("");
      setPage(0);
      select(null);
    });
    window.scrollTo(0, 0);
    questionInput.current?.focus({ preventScroll: true });
  }
  function continueChat() {
    const k = current.id;
    stick.current = true;
    // Render within the tap itself so mobile Safari allows the input to take focus.
    flushSync(() => {
      setChat(k);
      edit("");
      warn("");
      go(0);
    });
    const resetScroll = () => {
      window.scrollTo(0, 0);
      for (const el of [
        document.documentElement,
        document.body,
        document.querySelector("main"),
        document.querySelector(".view"),
        document.querySelector(".chatting"),
      ]) {
        if (el) el.scrollTop = 0;
      }
      if (logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight;
    };
    resetScroll();
    questionInput.current?.focus({ preventScroll: true });
    requestAnimationFrame(() => {
      if (!questionInput.current) return;
      resetScroll();
    });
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
          <LogoMark />
          <Wordmark />
        </button>
        <div className="mobileTopActions">
          <FeedbackButton className="feedbackMobile" onClick={(el) => setFeedback({ returnFocus: el })} />
          <span className="mobileAccount">{account}</span>
        </div>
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
          <FeedbackButton onClick={(el) => setFeedback({ returnFocus: el })} />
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
                setDialog({ kind: "clear" });
              }}
            >
              Clear session
            </button>
          )}
        </header>
        {error && <p role="alert">{error}</p>}
        <div className="wide" hidden={page !== 1}>
          <Schemes
            key={reset + (profileHint?.updated_at || "")}
            hint={profileHint}
            onAsk={askAboutScheme}
            prefill={schemePrefill}
          />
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
                    <button className="action" onClick={continueChat}>
                      Continue chat
                    </button>
                  )}
                  <button className="link" onClick={() => rename(current)}>
                    Rename
                  </button>
                  <button
                    className="link"
                    onClick={() => {
                      setDialog({ kind: "delete", id });
                    }}
                  >
                    Delete
                  </button>
                </div>
                <details>
                  <summary>Conversation ({current.turns.length})</summary>
                  {current.turns.map((r, i) => (
                    <Turn
                      key={i}
                      r={r}
                      onAskScheme={askAboutScheme}
                      disabled={busy}
                      onSeeSchemes={(filters) => {
                        setSchemePrefill({ filters });
                        go(1);
                      }}
                    />
                  ))}
                </details>
                <h2>Preparation checklist</h2>
                <small>Personal reminders, not filing requirements</small>
                {preparing.includes(current.id) && (
                  <p className="small subtle" role="status">
                    Updating the checklist and summary from your conversation…
                  </p>
                )}
                {!preparing.includes(current.id) &&
                  current.prep?.status === "fallback" &&
                  !current.turns.every((t) => t.key === "hello" || isLocalOnly(t)) && (
                    <p className="small subtle" role="status">
                      {current.prep.generated
                        ? "The latest update from your conversation was unavailable. Your existing checklist and summary are unchanged."
                        : "Could not create a checklist from this conversation. Showing general preparation steps instead."}
                    </p>
                  )}
                {answers &&
                  !preparing.includes(current.id) &&
                  preparationPayload(current).turns.length > 0 &&
                  (needsPreparation(current) || current.prep?.status === "fallback") && (
                    <p>
                      <button
                        type="button"
                        className="link"
                        onClick={() => void generatePreparation(current)}
                      >
                        Create checklist and summary from conversation
                      </button>
                    </p>
                  )}
                <Checklist
                  key={current.id}
                  record={current}
                  update={(fn) => updateRecord(current.id, fn)}
                />
                {current.summary?.length > 0 && (
                  <section className="conversationSummary" aria-label="From your conversation">
                    <h2>From your conversation</h2>
                    <small>AI-generated summary of key facts and open questions</small>
                    <ul>
                      {current.summary.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </section>
                )}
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
          <div className={thread || pending ? "center chatting" : "center"}>
            {thread || pending ? (
              <>
                <div className="chatbar">
                  <strong title={thread?.title || "New conversation"}>
                    {thread?.title || "New conversation"}
                  </strong>
                  {thread && (
                    <>
                      <button className="link" onClick={() => rename(thread)}>
                        Rename
                      </button>
                      <button className="link" onClick={() => open(thread.id)}>
                        Notes
                      </button>
                    </>
                  )}
                  {!signedIn && (
                    <button
                      type="button"
                      className="link clearChat"
                      onClick={() => setDialog({ kind: "clear" })}
                    >
                      Clear session
                    </button>
                  )}
                  <button className="action" onClick={home}>
                    New chat
                  </button>
                </div>
                {thread?.scheme && (
                  <div className="schemeContext" role="note">
                    <span className="schemeContextChip">
                      Asking about: <strong>{thread.scheme.name}</strong>
                    </span>
                    {thread.scheme.url && (
                      <a className="link small" href={thread.scheme.url} target="_blank" rel="noreferrer">
                        Official page ↗
                      </a>
                    )}
                    {!thread.turns.length && !pending && (
                      <div className="schemeSuggestions" aria-label="Suggested questions">
                        {SCHEME_QUESTIONS.map((sq) => (
                          <button
                            key={sq}
                            type="button"
                            className="schemeChip"
                            disabled={busy}
                            onClick={() => ask(sq)}
                          >
                            {sq}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                <div
                  className="chatScroll"
                  ref={logBox}
                  onScroll={(e) => {
                    const el = e.currentTarget;
                    stick.current =
                      el.scrollHeight - el.scrollTop - el.clientHeight < 80;
                  }}
                >
                <div role="log" aria-label="Conversation">
                  {(thread?.turns || []).map((r, i) => (
                    <Turn
                      key={i}
                      r={r}
                      onAskScheme={askAboutScheme}
                      disabled={busy}
                      onSeeSchemes={(filters) => {
                        setSchemePrefill({ filters });
                        go(1);
                      }}
                    />
                  ))}
                </div>
                {pending && <PendingTurn p={pending} />}
                {thread?.turns.at(-1)?.evidence?.incident &&
                  !thread?.turns.at(-1)?.answer && (
                    <div>
                      <p>Did you see it being taken?</p>
                      {[
                        "Yes, without permission",
                        "I only know it’s missing",
                      ].map((a, i) => (
                        <button
                          className="outline"
                          key={a}
                          onClick={() => {
                            updateRecord(thread.id, (thread) => ({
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
                            }));
                            const updated = recordsRef.current.find((r) => r.id === thread.id);
                            if (answers && updated && !isLocalOnly(updated.turns.at(-1)))
                              void generatePreparation(updated);
                          }}
                        >
                          {a}
                        </button>
                      ))}
                    </div>
                  )}
                {notice && <p role="status">{notice}</p>}
                <div ref={tail} />
                </div>
              </>
            ) : (
              <>
                <LogoMark />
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
                rows={thread || pending ? 1 : 3}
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
              {attachedImage && (
                <div className="photoChip">
                  <img src={attachedImage.dataUrl} alt="Attached preview" className="photoThumb" />
                  <span className="photoName">{attachedImage.name}</span>
                  <button
                    type="button"
                    className="link"
                    aria-label="Remove photo"
                    onClick={() => setAttachedImage(null)}
                  >
                    Remove
                  </button>
                </div>
              )}
              <input
                ref={imageInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/heic,image/heif,image/*"
                style={{ display: "none" }}
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  setImageBusy(true);
                  warn("");
                  try {
                    const prepared = await prepareImageForChat(file);
                    setAttachedImage(prepared);
                  } catch (err) {
                    warn(err?.message || "Could not prepare that photo.");
                  } finally {
                    setImageBusy(false);
                  }
                }}
              />
              <div className="row spread">
                <div className="composerLeft">
                  {answers && (
                    <button
                      type="button"
                      className="photoBtn"
                      disabled={busy || imageBusy}
                      aria-label="Attach photo"
                      title="Attach photo (JPG, PNG, WebP, HEIC)"
                      onClick={() => {
                        let acked = false;
                        try {
                          acked = localStorage.getItem(IMAGE_PRIVACY_ACK_KEY) === "1";
                        } catch {}
                        if (!acked) {
                          setImagePrivacyOpen(true);
                        } else {
                          imageInputRef.current?.click();
                        }
                      }}
                    >
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                        <circle cx="12" cy="13" r="4" />
                      </svg>
                      <span>{imageBusy ? "Preparing…" : "Photo"}</span>
                    </button>
                  )}
                  <small>Leave out names, IDs and addresses.</small>
                </div>
                <button
                  className="action send"
                  disabled={busy || !draft.trim()}
                  aria-label="Ask Nyaya"
                >
                  {busy ? "…" : "↑"}
                </button>
              </div>
            </form>
            {!thread && !pending && (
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
              <summary>Coverage, scope and privacy</summary>
              <p>
                <strong>Indian laws covered:</strong> 827 Central Acts of India
                (34,021 sections) from India Code (indiacode.gov.in), plus
                Bharatiya Nyaya Sanhita (BNS, 2023 — 358 sections), Bharatiya
                Nagarik Suraksha Sanhita (BNSS, 2023 — 531 sections), and
                Bharatiya Sakshya Adhiniyam (BSA, 2023 — 170 sections) from the
                NCRB Sankalan Portal (in force 1 July 2024), and 500 articles of
                the Constitution of India (Legislative Department edition, as on
                11 November 2025) — 35,580 provisions in total. When indexed
                acts do not cover a question, NyayaGPT can also search
                whitelisted official Indian government websites.
              </p>
              <p>
                <strong>Government schemes:</strong> 5,185 central and state
                schemes (758 central and 4,427 state across 36 states and union
                territories) indexed from myScheme.gov.in (last refreshed 2
                January 2027, updated weekly), plus emergency and legal aid
                contacts.
              </p>
              <p>
                <strong>Memory and privacy:</strong> Signed-in users get
                conversational memory within each chat, with chats and notes
                stored in Supabase until you delete them. Optional profile
                details are used only to suggest schemes. Guest chats stay in
                this tab until cleared, closed or idle for 30 minutes. Before your
                question and recent chat history are sent to the AI provider,
                personal identifiers such as phone numbers, email addresses,
                Aadhaar, PAN and similar IDs are hidden. After each answer, the
                current conversation is also sent with the same identifiers hidden
                to create that matter&apos;s checklist and summary, for both guests and
                signed-in users. Your own notes are not sent.
                Optional feedback, if you choose to send it, is stored privately
                with basic browser and page information.
              </p>
              <p>
                <strong>Not covered yet:</strong> State-specific statutes, case
                law and court judgments, and cross-session memory.
              </p>
              <p>
                <strong>General information only, not legal advice.</strong>{" "}
                Verify legal questions with a qualified advocate or NALSA
                (15100), and confirm scheme eligibility on the official portal.
              </p>
              {(cloud || answers) && (
                <label>
                  Optional private pilot · Enter your access code to{" "}
                  {answers
                    ? "let Groq write answers from the retrieved Indian law text"
                    : "send unmatched questions to Groq for topic selection"}
                  {answers && cloud
                    ? ", and to send unmatched questions to Groq for topic selection"
                    : ""}
                  . Remove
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
        {dialog && (
          <dialog
            ref={modal}
            className="login"
            aria-labelledby="dialogTitle"
            onClose={() => setDialog(null)}
          >
            <form
              method="dialog"
              onSubmit={() => {
                if (dialog.kind === "rename") {
                  const title = name.trim();
                  if (title)
                    updateRecord(dialog.record.id, (found) => ({
                      ...found,
                      title: title.slice(0, 100),
                      renamed: true,
                      title_source: "user",
                    }));
                } else if (dialog.kind === "delete") remove(dialog.id);
                else clearSession();
              }}
            >
              <h2 id="dialogTitle">
                {dialog.kind === "rename"
                  ? "Rename chat"
                  : dialog.kind === "delete"
                    ? "Delete this chat?"
                    : "Clear this session?"}
              </h2>
              {dialog.kind === "rename" ? (
                <label>
                  Matter name
                  <input
                    value={name}
                    maxLength={100}
                    autoFocus
                    onChange={(e) => setName(e.target.value)}
                  />
                </label>
              ) : (
                <p>
                  {dialog.kind === "delete"
                    ? "This removes the chat and its notes. This cannot be undone."
                    : "This removes guest chats, notes and checklists from this tab."}
                </p>
              )}
              <div className="row">
                <button
                  type="button"
                  className="outline"
                  autoFocus={dialog.kind !== "rename"}
                  onClick={() => modal.current?.close()}
                >
                  Cancel
                </button>
                <button
                  className="action"
                  disabled={dialog.kind === "rename" && !name.trim()}
                >
                  {dialog.kind === "rename" ? "Save" : "Delete"}
                </button>
              </div>
            </form>
          </dialog>
        )}
        {feedback && (
          <FeedbackDialog
            signedIn={signedIn}
            userEmail={userEmail}
            getAccessToken={getAccessToken}
            page={["ask", "schemes", "my-matters"][page]}
            returnFocus={feedback.returnFocus}
            onClose={() => setFeedback(null)}
          />
        )}
        <footer>
          General information only ·{" "}
          <a href={help} target="_blank" rel="noreferrer">
            Legal help 15100
          </a>{" "}
          · <a href="tel:112">Emergency 112</a>
        </footer>
      </div>
      {imagePrivacyOpen && (
        <div className="dialogBackdrop" role="dialog" aria-modal="true" aria-label="Photo privacy notice">
          <div className="dialogCard">
            <h3>Before you attach a photo</h3>
            <p>
              Photos may contain personal details — such as vehicle number plates, faces, IDs, or addresses — that NyayaGPT cannot automatically hide.
            </p>
            <p className="small subtle">
              Your photo is resized on your device, is never stored on our servers, and is used only to answer this message.
            </p>
            <div className="row spread">
              <button type="button" className="outline" onClick={() => setImagePrivacyOpen(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="action"
                onClick={() => {
                  try {
                    localStorage.setItem(IMAGE_PRIVACY_ACK_KEY, "1");
                  } catch {}
                  setImagePrivacyOpen(false);
                  imageInputRef.current?.click();
                }}
              >
                Choose photo
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
