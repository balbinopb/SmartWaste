"use client";

import { useEffect } from "react";

/**
 * Progressive-enhancement fallback for browsers without native CSS
 * `animation-timeline: view()` + `animation-range: entry`.
 * Respects `prefers-reduced-motion` and leaves elements visible by default.
 */
export function ScrollRevealObserver() {
  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof CSS === "undefined" ||
      CSS.supports("(animation-timeline: view()) and (animation-range: entry)") ||
      !window.matchMedia("(prefers-reduced-motion: no-preference)").matches
    ) {
      return;
    }

    const targets = Array.from(document.querySelectorAll<HTMLElement>(".scroll-reveal"));
    if (targets.length === 0) return;

    const viewportH = window.innerHeight || 800;
    for (const el of targets) {
      const rect = el.getBoundingClientRect();
      if (rect.top > viewportH * 0.92) {
        el.dataset.revealState = "pending";
      }
    }

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const el = entry.target as HTMLElement;
            el.dataset.revealState = "visible";
            observer.unobserve(el);
          }
        }
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 }
    );

    for (const el of targets) {
      if (el.dataset.revealState === "pending") {
        observer.observe(el);
      }
    }

    return () => observer.disconnect();
  }, []);

  return null;
}
