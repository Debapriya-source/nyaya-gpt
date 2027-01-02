"use client";
import { officialSchemeUrl } from "../lib/scheme-chat.mjs";

export default function ChatSchemes({ data, onAsk, onSeeAll, disabled = false }) {
  if (!data || !Array.isArray(data.schemes) || !data.schemes.length) return null;
  const item = (s) => (
    <li key={s.id} className="chatSchemeItem">
      <div className="chatSchemeName">
        <a href={officialSchemeUrl(s.id)} target="_blank" rel="noreferrer">
          {s.name} ↗
        </a>
      </div>
      <div className="chatSchemeMeta">{s.level}</div>
      {s.benefit && <p className="chatSchemeBenefit">{s.benefit}</p>}
      <button
        type="button"
        className="outline chatSchemeAsk"
        aria-label={"Ask about " + s.name}
        disabled={disabled}
        onClick={() => onAsk?.(s, data.filters || {})}
      >
        Ask about this
      </button>
    </li>
  );
  const first = data.schemes.slice(0, 3);
  const rest = data.schemes.slice(3);
  return (
    <section className="chatSchemes" aria-label="Schemes you may qualify for">
      <h3>Schemes you may qualify for</h3>
      {data.needsState && (
        <p className="chatSchemeNudge">
          Showing central schemes.{" "}
          <button type="button" className="link" disabled={disabled} onClick={() => onSeeAll?.(data.filters || {})}>
            Set your state in Schemes
          </button>{" "}
          or tell me your state to see state schemes too.
        </p>
      )}
      {data.support === "domestic-violence" && (
        <p className="chatSchemeNudge">
          <a href="https://wcd.gov.in/offerings/one-stop-centre-scheme" target="_blank" rel="noreferrer">
            One Stop Centres ↗
          </a>{" "}
          provide medical, legal, shelter and counselling support to women affected by violence.
        </p>
      )}
      <ul>{first.map(item)}</ul>
      {rest.length > 0 && (
        <details className="chatSchemeMore">
          <summary>{rest.length} more {rest.length === 1 ? "scheme" : "schemes"}</summary>
          <ul>{rest.map(item)}</ul>
        </details>
      )}
      <div className="chatSchemeFooter">
        <small>Check the official page to confirm eligibility.</small>
        <button type="button" className="link" disabled={disabled} onClick={() => onSeeAll?.(data.filters || {})}>
          See all in Schemes →
        </button>
      </div>
    </section>
  );
}
