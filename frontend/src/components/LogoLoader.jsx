"use client";
import { useEffect, useRef, useState } from "react";
import { LOGO_PATHS, LOGO_STROKE, LOGO_VIEWBOX } from "../lib/logo.mjs";
import { LogoGradient, Wordmark, useLogoId } from "./Logo";

const START = 120;
const DRAW = 1800;
const HOLD = 650;
const FADE = 350;
const CYCLE = START + DRAW + HOLD + FADE;

function colorAt(y) {
  const t = Math.max(0, Math.min(1, (y - 4) / 92));
  if (t <= 0.16) return "#FF9933";
  if (t >= 0.84) return "#138808";
  if (t >= 0.42 && t <= 0.58) return "#0B1F4D";
  const a = t < 0.42 ? [255, 153, 51] : [11, 31, 77];
  const b = t < 0.42 ? [11, 31, 77] : [19, 136, 8];
  const f = t < 0.42 ? (t - 0.16) / 0.26 : (t - 0.58) / 0.26;
  return "rgb(" + a.map((v, i) => Math.round(v + (b[i] - v) * f)).join(",") + ")";
}

function ease(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

// size is the height of the mark in CSS pixels.
export default function LogoLoader({ size = 28, className = "" }) {
  const id = useLogoId();
  const svgRef = useRef(null);
  const groupRef = useRef(null);
  const dotRef = useRef(null);
  const [reduced, setReduced] = useState(false);
  const small = size <= 36;

  useEffect(() => {
    const media = typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
    const svg = svgRef.current;
    const paths = [...svg.querySelectorAll("[data-loader-path]")];
    const group = groupRef.current;
    const dot = dotRef.current;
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
      setReduced(reduce);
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
        dot.setAttribute("fill", colorAt(point.y));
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

  return (
    <svg
      ref={svgRef}
      className={"logoLoader " + className}
      data-reduced-motion={reduced ? "true" : "false"}
      viewBox={LOGO_VIEWBOX}
      width={Math.round(size * 1.74 * 100) / 100}
      height={size}
      fill="none"
      aria-hidden="true"
      focusable="false"
    >
      <LogoGradient id={id} />
      <g ref={groupRef} className="logoLoaderArt">
        <g
          stroke={"url(#" + id + ")"}
          strokeWidth={small ? 6.4 : LOGO_STROKE}
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          {LOGO_PATHS.map((d, i) => (
            <path
              key={i}
              data-loader-path=""
              d={d}
              pathLength="100"
              strokeDasharray="100 120"
              strokeDashoffset="100"
              className="logoLoaderPath"
            />
          ))}
        </g>
        <circle ref={dotRef} className="logoLoaderDot" cx="6" cy="84" r={small ? 4.8 : 4.2} fill="#FF9933" />
      </g>
    </svg>
  );
}

export function BrandSplash() {
  return (
    <div className="brandSplash" role="status" aria-live="polite">
      <LogoLoader size={88} className="brandSplashMark" />
      <div className="brandSplashWord" aria-hidden="true"><Wordmark /></div>
      <span className="brandSrOnly">Opening NyayaGPT…</span>
    </div>
  );
}
