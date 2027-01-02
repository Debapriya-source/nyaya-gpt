"use client";
import { useEffect, useRef } from "react";
import {
  LOGO_DRAW_PATHS,
  LOGO_MARK_TRANSFORM,
  LOGO_VIEWBOX,
} from "../lib/logo.mjs";
import { Wordmark, logoBody, logoDefs, useLogoId } from "./Logo";

const START = 120;
const DRAW = 1800;
const HOLD = 650;
const FADE = 350;
const CYCLE = START + DRAW + HOLD + FADE;

function ease(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

// size is the height of the mark in CSS pixels.
export default function LogoLoader({ size = 28, className = "" }) {
  const id = useLogoId();
  const maskId = id + "-mask";
  const svgRef = useRef(null);
  const small = size <= 36;
  const ratio = 454 / 242;

  useEffect(() => {
    const media = typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
    const svg = svgRef.current;
    const paths = [...svg.querySelectorAll("[data-loader-path]")];
    const group = svg.querySelector(".logoLoaderArt");
    const dot = svg.querySelector(".logoLoaderDot");
    const word = svg.parentElement?.querySelector(".brandSplashWord");
    let frame = 0;
    let stopped = false;

    function showStatic() {
      for (const path of paths) {
        path.setAttribute("stroke-dasharray", "100 100");
        path.setAttribute("stroke-dashoffset", "0");
        path.style.visibility = "visible";
      }
      group.style.opacity = "1";
      dot.style.visibility = "hidden";
      if (word) word.style.opacity = "1";
    }

    function start() {
      cancelAnimationFrame(frame);
      const reduce = Boolean(media?.matches);
      svg.setAttribute("data-reduced-motion", reduce ? "true" : "false");
      if (reduce || paths.some((path) => typeof path.getTotalLength !== "function")) {
        showStatic();
        return;
      }
      const lengths = paths.map((path) => path.getTotalLength());
      const total = lengths.reduce((a, b) => a + b, 0);
      const began = performance.now();

      function tick(now) {
        if (stopped) return;
        const elapsed = Math.max(0, now - began);
        const t = elapsed % CYCLE;
        const progress = ease(Math.max(0, Math.min(1, (t - START) / DRAW)));
        const distance = progress * total;
        let before = 0;
        let active = paths.length - 1;
        paths.forEach((path, i) => {
          const local = Math.max(0, Math.min(1, (distance - before) / lengths[i]));
          path.setAttribute("stroke-dasharray", "100 120");
          path.setAttribute("stroke-dashoffset", String(100 - local * 100));
          path.style.visibility = local > 0 ? "visible" : "hidden";
          if (distance >= before && (distance < before + lengths[i] || i === paths.length - 1)) active = i;
          before += lengths[i];
        });

        let offset = 0;
        for (let i = 0; i < active; i++) offset += lengths[i];
        const point = paths[active].getPointAtLength(Math.max(0, Math.min(lengths[active], distance - offset)));
        dot.setAttribute("cx", String(point.x));
        dot.setAttribute("cy", String(point.y));
        dot.style.visibility = t < START + DRAW ? "visible" : "hidden";
        dot.setAttribute("opacity", String(Math.min(1, t / START)));

        const fadeStart = START + DRAW + HOLD;
        group.style.opacity = t <= fadeStart ? "1" : String(Math.max(0, 1 - (t - fadeStart) / FADE));
        if (word) {
          const reveal = Math.max(0, Math.min(1, (t - START - DRAW) / 300));
          const fade = t <= fadeStart ? 1 : Math.max(0, 1 - (t - fadeStart) / FADE);
          word.style.opacity = String(reveal * fade);
        }
        frame = requestAnimationFrame(tick);
      }
      tick(began);
    }

    if (typeof requestAnimationFrame !== "function" || typeof cancelAnimationFrame !== "function") {
      showStatic();
      return;
    }
    start();
    media?.addEventListener?.("change", start);
    return () => {
      stopped = true;
      cancelAnimationFrame(frame);
      media?.removeEventListener?.("change", start);
    };
  }, []);

  const strokes = LOGO_DRAW_PATHS.map(
    (p) =>
      `<path data-loader-path="" class="logoLoaderPath" d="${p.d}" pathLength="100" stroke-dasharray="100 120" stroke-dashoffset="100" fill="none" stroke="#fff" stroke-width="${small ? 22 : 13}" stroke-linecap="round" stroke-linejoin="round"/>`,
  ).join("");

  return (
    <svg
      ref={svgRef}
      className={"logoLoader " + className}
      data-reduced-motion="false"
      viewBox={LOGO_VIEWBOX}
      width={Math.round(size * ratio * 100) / 100}
      height={size}
      aria-hidden="true"
      focusable="false"
      dangerouslySetInnerHTML={{
        __html:
          logoDefs(id, small) +
          `<defs><mask id="${maskId}" maskUnits="userSpaceOnUse" x="421" y="135" width="454" height="242"><g transform="translate(420 134)">${strokes}</g></mask></defs>` +
          `<g class="logoLoaderArt" mask="url(#${maskId})"><g transform="${LOGO_MARK_TRANSFORM}">${logoBody(id, small)}</g></g>` +
          `<g transform="translate(420 134)"><circle class="logoLoaderDot" cx="10.7" cy="216.7" r="${small ? 5.2 : 4.4}" fill="#E9822E"/></g>`,
      }}
    />
  );
}

export function BrandSplash() {
  return (
    <div className="brandSplash" role="status" aria-live="polite">
      <LogoLoader size={96} className="brandSplashMark" />
      <div className="brandSplashWord" aria-hidden="true"><Wordmark /></div>
      <span className="brandSrOnly">Opening NyayaGPT…</span>
    </div>
  );
}
