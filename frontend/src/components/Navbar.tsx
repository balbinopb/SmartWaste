"use client";

import { ArrowUpRight, RefreshCw } from "lucide-react";
import { getApiBaseUrl } from "@/lib/api";
import type { ServerState } from "@/lib/types";
import { SmartWasteLogo } from "./SmartWasteLogo";

interface NavbarProps {
  serverState: ServerState;
  onRetryHealth: () => void;
}

const LINKS = [
  { href: "#playground", label: "Playground" },
  { href: "#analytics", label: "Analytics" },
  { href: "#taxonomy", label: "Taxonomy" },
  { href: "#architecture", label: "Architecture" },
  { href: "#specs", label: "Specs & Team" },
];

export function Navbar({ serverState, onRetryHealth }: NavbarProps) {
  let dotClass = "bg-ds-status-neutral";
  let statusText = "Checking API";
  let shortStatusText = "Checking";

  if (serverState.kind === "ready") {
    dotClass = "bg-ds-status-success";
    statusText = "Model Ready";
    shortStatusText = "Ready";
  } else if (serverState.kind === "model_missing") {
    dotClass = "bg-ds-status-warning";
    statusText = "No Checkpoint";
    shortStatusText = "No Model";
  } else if (serverState.kind === "waking") {
    dotClass = "bg-ds-status-warning motion-safe:animate-pulse";
    statusText = "Waking Space";
    shortStatusText = "Waking";
  } else if (serverState.kind === "offline") {
    dotClass = "bg-ds-error";
    statusText = "API Offline";
    shortStatusText = "Offline";
  }

  return (
    <>
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:start-4 focus:top-2 focus:z-50 focus:rounded-ds-pill focus:bg-ds-primary focus:px-4 focus:py-2 focus:text-xs focus:font-medium focus:text-ds-on-primary focus:outline-2 focus:outline-offset-2 focus:outline-ds-focus-blue"
      >
        Skip to content
      </a>

      {/* Announcement Strip (scrolls away so sticky header stays compact) */}
      <div className="flex min-h-9 items-center justify-center bg-ds-cohere-black px-4 py-1.5 text-center text-xs text-ds-on-dark">
        <p className="leading-snug">
          <span className="font-mono-label text-xs uppercase text-ds-pale-green">
            CV Research
          </span>
          <span className="mx-2 text-white/30" aria-hidden="true">
            ·
          </span>
          <span className="text-white/90">
            Telkom University Final Project — YOLOv8n Waste Detection on TACO 6-Class
          </span>
          <a
            href={`${getApiBaseUrl()}/docs`}
            target="_blank"
            rel="noreferrer"
            className="ms-2.5 hidden items-center gap-1 underline underline-offset-4 hover:text-ds-pale-green sm:inline-flex"
          >
            API Docs
            <ArrowUpRight
              className="h-3.5 w-3.5 shrink-0"
              strokeWidth={1.5}
              absoluteStrokeWidth
              aria-hidden="true"
            />
          </a>
        </p>
      </div>

      {/* 3-Zone Editorial Nav */}
      <header className="sticky top-0 z-30 border-b border-ds-hairline bg-ds-canvas/95 backdrop-blur">
        <div className="mx-auto flex min-h-16 max-w-7xl flex-wrap items-center justify-between gap-x-3 gap-y-2 px-4 py-2 sm:px-8">
          <a href="#top" className="flex min-w-0 items-center gap-3">
            <SmartWasteLogo className="h-8 w-8 shrink-0" />
            <span className="font-display text-lg font-medium tracking-tight text-ds-cohere-black sm:text-xl">
              SmartWaste AI
            </span>
            <span className="hidden rounded-ds-xs bg-ds-soft-stone px-2 py-0.5 font-mono-label text-xs uppercase text-ds-body-muted sm:inline-block">
              v1.0
            </span>
          </a>

          <nav
            className="hidden items-center gap-7 text-sm text-ds-body-muted lg:flex"
            aria-label="Primary sections"
          >
            {LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="transition-colors duration-150 ease-out hover:text-ds-cohere-black"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onRetryHealth}
              aria-label={`${statusText} — Refresh Hugging Face Space API status`}
              className="inline-flex items-center gap-2 rounded-ds-pill border border-ds-border-control bg-ds-canvas ps-3 pe-2.5 py-1.5 text-xs text-ds-ink transition-[scale,color,background-color,border-color] duration-150 ease-out hover:border-ds-primary enabled:active:scale-[0.96]"
            >
              <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} aria-hidden="true" />
              <span className="sm:hidden">{shortStatusText}</span>
              <span className="hidden sm:inline">{statusText}</span>
              <RefreshCw
                className="h-3.5 w-3.5 shrink-0 text-ds-body-muted"
                strokeWidth={1.75}
                absoluteStrokeWidth
                aria-hidden="true"
              />
            </button>

            <a
              href="#playground"
              className="rounded-ds-pill border border-ds-border-control bg-ds-canvas px-4 py-2 text-xs font-medium text-ds-ink transition-[scale,color,background-color,border-color] duration-150 ease-out hover:border-ds-primary not-disabled:active:scale-[0.96] sm:px-5 sm:text-sm"
            >
              Try Demo
            </a>
          </div>
        </div>
      </header>
    </>
  );
}
