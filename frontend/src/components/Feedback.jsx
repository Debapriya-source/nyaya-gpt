"use client";
import { useEffect, useId, useRef, useState } from "react";

const LABELS = ["Very poor", "Poor", "Okay", "Good", "Excellent"];
const MAX = 2000;

export function FeedbackButton({ className = "", onClick }) {
  return (
    <button
      type="button"
      className={"feedbackButton " + className}
      aria-haspopup="dialog"
      aria-label="Send feedback"
      title="Send feedback"
      onClick={(e) => onClick(e.currentTarget)}
    >
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8v.5z" />
      </svg>
      <span className="feedbackLabel">Send feedback</span>
    </button>
  );
}

export default function FeedbackDialog({ signedIn, userEmail, getAccessToken, page, returnFocus, onClose }) {
  const uid = useId();
  const ref = useRef(null);
  const sendingRef = useRef(false);
  const doneRef = useRef(null);
  const [rating, setRating] = useState(null);
  const [hover, setHover] = useState(0);
  const [message, setMessage] = useState("");
  const [email, setEmail] = useState("");
  const [asGuest, setAsGuest] = useState(false);
  const [sending, setSending] = useState(false);
  const [sent, setSent] = useState(false);
  const [error, setError] = useState("");
  const linked = signedIn && !asGuest;
  const ready = rating !== null || message.trim().length > 0;

  useEffect(() => {
    const el = ref.current;
    if (el && !el.open) {
      if (typeof el.showModal === "function") el.showModal();
      else el.setAttribute("open", "");
    }
    return () => {
      if (el?.open && typeof el.close === "function") el.close();
      if (returnFocus && typeof returnFocus.focus === "function" && returnFocus.isConnected)
        returnFocus.focus();
    };
  }, [returnFocus]);

  useEffect(() => {
    if (sent) doneRef.current?.focus();
  }, [sent]);

  async function sessionExpired() {
    setAsGuest(true);
    setError("Your sign-in has expired. You can still send this feedback as a guest.");
  }

  async function submit(e) {
    e.preventDefault();
    if (sendingRef.current) return;
    if (!ready) {
      setError("Choose a star rating or write a message.");
      return;
    }
    sendingRef.current = true;
    setSending(true);
    setError("");
    try {
      let token = null;
      if (linked) {
        token = getAccessToken ? await getAccessToken() : null;
        if (!token) {
          await sessionExpired();
          return;
        }
      }
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(token ? { "X-Supabase-Authorization": "Bearer " + token } : {}),
        },
        body: JSON.stringify({
          rating,
          message,
          page,
          ...(!linked && email.trim() ? { contact_email: email.trim() } : {}),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.status === 401) {
        await sessionExpired();
        return;
      }
      if (!res.ok) {
        setError(data.error || "We couldn't save your feedback. Please try again.");
        return;
      }
      setSent(true);
    } catch {
      setError("We couldn't save your feedback. Check your connection and try again.");
    } finally {
      sendingRef.current = false;
      setSending(false);
    }
  }

  const titleId = uid + "-title";
  const shown = hover || rating || 0;
  return (
    <dialog
      ref={ref}
      className="login authDialog feedbackDialog"
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        if (!sendingRef.current) onClose();
      }}
    >
      <button type="button" className="link dialogClose" onClick={onClose} disabled={sending} aria-label="Close feedback">
        Close
      </button>
      {sent ? (
        <div className="feedbackThanks">
          <div className="feedbackCheck" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="m5 12 4 4L19 6" />
            </svg>
          </div>
          <h2 id={titleId}>Thank you!</h2>
          <p role="status">Your feedback has been sent. It helps us make NyayaGPT better.</p>
          <button type="button" className="action feedbackDone" ref={doneRef} onClick={onClose}>
            Done
          </button>
        </div>
      ) : (
        <>
          <h2 id={titleId}>Send feedback</h2>
          <p>Tell us what worked or what we could improve. Give a rating, write a message, or both.</p>
          <form onSubmit={submit}>
            <fieldset className="feedbackRating" disabled={sending}>
              <legend>
                Your rating <span className="optionalTag">optional</span>
              </legend>
              <div className="feedbackStars" onMouseLeave={() => setHover(0)}>
                {LABELS.map((label, i) => {
                  const n = i + 1;
                  const id = uid + "-star-" + n;
                  return (
                    <span className="feedbackStar" key={n} onMouseEnter={() => setHover(n)}>
                      <input
                        type="radio"
                        id={id}
                        name={uid + "-rating"}
                        value={n}
                        checked={rating === n}
                        onChange={() => {
                          setRating(n);
                          setError("");
                        }}
                        aria-label={n + (n === 1 ? " star" : " stars") + " – " + label}
                      />
                      <label htmlFor={id} className={n <= shown ? "filled" : ""} title={label}>
                        <svg viewBox="0 0 24 24" aria-hidden="true" strokeWidth="1.5" strokeLinejoin="round">
                          <path d="m12 2.8 2.83 5.74 6.33.92-4.58 4.46 1.08 6.3L12 17.24l-5.66 2.98 1.08-6.3L2.84 9.46l6.33-.92z" />
                        </svg>
                      </label>
                    </span>
                  );
                })}
              </div>
              <div className="feedbackRatingNote">
                <small>{shown ? shown + " of 5 · " + LABELS[shown - 1] : "Use the arrow keys or select a star"}</small>
                {rating !== null && (
                  <button type="button" className="feedbackClear" onClick={() => setRating(null)}>
                    Clear rating
                  </button>
                )}
              </div>
            </fieldset>

            <div className="feedbackField">
              <label htmlFor={uid + "-message"}>
                Your comments <span className="optionalTag">optional</span>
              </label>
              <textarea
                id={uid + "-message"}
                rows={4}
                maxLength={MAX}
                value={message}
                disabled={sending}
                placeholder="Share a suggestion or tell us about a problem…"
                aria-describedby={uid + "-count " + uid + "-privacy"}
                onChange={(e) => {
                  setMessage(e.target.value);
                  setError("");
                }}
              />
              <div className="feedbackMessageNote">
                <small id={uid + "-privacy"}>Please don&apos;t include personal details or sensitive case information.</small>
                <small id={uid + "-count"}>{message.length}/{MAX}</small>
              </div>
            </div>

            {linked ? (
              <small className="feedbackLinked">
                Your feedback will be linked to your account{userEmail ? " (" + userEmail + ")" : ""}.
              </small>
            ) : (
              <div className="feedbackField">
                <label htmlFor={uid + "-email"}>
                  Email, if you&apos;d like a reply <span className="optionalTag">optional</span>
                </label>
                <input
                  id={uid + "-email"}
                  type="email"
                  autoComplete="email"
                  inputMode="email"
                  maxLength={254}
                  placeholder="you@example.com"
                  value={email}
                  disabled={sending}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
            )}

            <p className="authError" role="alert">{error}</p>
            <div className="row feedbackActions">
              <button type="button" className="outline" onClick={onClose} disabled={sending}>
                Cancel
              </button>
              <button type="submit" className="action" disabled={!ready || sending}>
                {sending ? "Sending…" : "Send feedback"}
              </button>
            </div>
          </form>
        </>
      )}
    </dialog>
  );
}
