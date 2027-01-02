"use client";
import { useId } from "react";
import { LOGO_PATHS, LOGO_STOPS, LOGO_STROKE, LOGO_VIEWBOX } from "../lib/logo.mjs";

export function LogoGradient({ id }) {
  return (
    <defs>
      <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="0" y1="4" x2="0" y2="96">
        {LOGO_STOPS.map(([offset, color]) => (
          <stop key={offset} offset={offset} stopColor={String(color)} />
        ))}
      </linearGradient>
    </defs>
  );
}

export function useLogoId() {
  return "nyaya-logo-" + useId().replace(/[^a-zA-Z0-9_-]/g, "");
}

export default function LogoMark({ className = "" }) {
  const id = useLogoId();
  return (
    <svg
      className={"brandMark " + className}
      viewBox={LOGO_VIEWBOX}
      fill="none"
      aria-hidden="true"
      focusable="false"
      data-brand="nyaya-n"
    >
      <LogoGradient id={id} />
      <g stroke={"url(#" + id + ")"} strokeWidth={LOGO_STROKE} strokeLinecap="round" strokeLinejoin="round">
        {LOGO_PATHS.map((d, i) => <path key={i} d={d} />)}
      </g>
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="brandWordmark">
      <span className="brandSerif">Nyaya</span><span className="brandSans">GPT</span>
    </span>
  );
}

export function LogoFull({ compact = false }) {
  return (
    // Decorative because the dialog itself is labelled.
    // eslint-disable-next-line @next/next/no-img-element
    <img
      className={"brandFull" + (compact ? " brandFullCompact" : "")}
      src="/brand/logo-full.svg"
      alt=""
      width={compact ? 132 : 180}
      height={compact ? 97 : 132}
    />
  );
}
