"use client";

import { ArrowUpRight, RefreshCw } from "lucide-react";
import { getApiBaseUrl } from "@/lib/api";
import type { ServerState } from "@/lib/types";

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
  let dotClass = "bg-ds-muted";
  let statusText = "Checking API";

  if (serverState.kind === "ready") {
    dotClass = "bg-emerald-500";
    statusText = "Model Ready";
  } else if (serverState.kind === "model_missing") {
    dotClass = "bg-amber-500";
    statusText = "No Checkpoint";
  } else if (serverState.kind === "waking") {
    dotClass = "bg-amber-400 animate-pulse";
    statusText = "Waking Space";
  } else if (serverState.kind === "offline") {
    dotClass = "bg-ds-error";
    statusText = "API Offline";
  }

  return (
    <div className="sticky top-0 z-30">
      {/* Announcement Strip */}
      <div className="flex h-9 items-center justify-center bg-ds-cohere-black px-4 text-center text-xs text-ds-on-dark">
        <p className="truncate">
          <span className="font-mono-label text-[11px] uppercase text-ds-coral">
            CV Research
          </span>
          <span className="mx-2 text-white/30">·</span>
          <span className="text-white/85">
            Telkom University Final Project — YOLOv8n Waste Detection on TACO 6-Class
          </span>
          <a
            href={`${getApiBaseUrl()}/docs`}
            target="_blank"
            rel="noreferrer"
            className="ml-2.5 hidden items-center gap-0.5 underline underline-offset-4 hover:text-ds-pale-green sm:inline-flex"
          >
            API Docs
            <ArrowUpRight className="h-3 w-3" />
          </a>
        </p>
      </div>

      {/* 3-Zone Editorial Nav */}
      <header className="border-b border-ds-hairline bg-ds-canvas/95 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-8">
          <a href="#top" className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-ds-deep-green" />
            <span className="font-display text-lg font-medium tracking-tight text-ds-cohere-black">
              SmartWaste AI
            </span>
            <span className="hidden rounded-ds-xl border border-ds-hairline px-2 py-0.5 font-mono-label text-[10px] uppercase text-ds-slate sm:inline-block">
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
                className="transition-colors hover:text-ds-cohere-black"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onRetryHealth}
              title="Refresh Hugging Face Space API status"
              className="inline-flex items-center gap-2 rounded-ds-pill border border-ds-hairline bg-ds-canvas px-3 py-1.5 text-xs text-ds-ink transition-colors hover:border-ds-primary"
            >
              <span className={`h-2 w-2 rounded-full ${dotClass}`} />
              <span className="hidden sm:inline">{statusText}</span>
              <RefreshCw className="h-3 w-3 text-ds-slate" />
            </button>

            <a
              href="#playground"
              className="rounded-ds-pill bg-ds-primary px-4 py-2 text-xs font-medium text-ds-on-primary transition-opacity hover:opacity-90 sm:px-5 sm:text-sm"
            >
              Try Demo
            </a>
          </div>
        </div>
      </header>
    </div>
  );
}
