"use client";
import { useId } from "react";
import {
  LOGO_BODY,
  LOGO_DEFS,
  LOGO_THICK_CLIP,
  LOGO_MARK_TRANSFORM,
  LOGO_VIEWBOX,
  WORDMARK_PATHS,
  WORDMARK_VIEWBOX,
} from "../lib/logo.mjs";

export function useLogoId() {
  return "nyaya-logo-" + useId().replace(/[^a-zA-Z0-9_-]/g, "");
}

export function logoDefs(id, thick = false) {
  const defs = LOGO_DEFS.replaceAll('id="sil"', `id="${id}"`);
  if (!thick) return defs;
  return defs.replace("</defs>", LOGO_THICK_CLIP.replace('id="sil-thick"', `id="${id}-thick"`) + "</defs>");
}

export function logoBody(id, thick = false) {
  return LOGO_BODY.replaceAll("url(#sil)", thick ? `url(#${id}-thick)` : `url(#${id})`);
}

// small: same shapes with strokes thickened so the hairlines stay legible below ~36px (chat avatar).
export default function LogoMark({ className = "", small = false }) {
  const id = useLogoId();
  return (
    <svg
      className={"brandMark " + className}
      viewBox={LOGO_VIEWBOX}
      aria-hidden="true"
      focusable="false"
      data-brand="nyaya-n"
      dangerouslySetInnerHTML={{
        __html:
          logoDefs(id, small) +
          `<g transform="${LOGO_MARK_TRANSFORM}">${logoBody(id, small)}</g>`,
      }}
    />
  );
}

export function Wordmark() {
  return (
    <span className="brandWordmark">
    <span className="brandSrOnly">NyayaGPT</span>
    <svg
      viewBox={WORDMARK_VIEWBOX}
      aria-hidden="true"
      focusable="false"
      dangerouslySetInnerHTML={{
        __html: `<g transform="scale(0.1666667)">${WORDMARK_PATHS}</g>`,
      }}
    />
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
      height={compact ? 98 : 134}
    />
  );
}
