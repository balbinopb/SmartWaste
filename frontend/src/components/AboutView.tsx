"use client";

import { getApiBaseUrl } from "@/lib/api";
import { getClassMeta, WASTE_CLASSES } from "@/lib/types";

export function AboutView() {
  return (
    <div className="space-y-6">
      <section className="relative overflow-hidden rounded-[22px] border border-[#dcebe0] bg-gradient-to-br from-[#e5f4eb] via-[#f1f7ef] to-[#f8faf5] p-6 sm:p-8 shadow-sm">
        <div className="pointer-events-none absolute -right-12 -top-24 h-56 w-56 rounded-full border border-[#b9dac5] shadow-[0_0_0_24px_rgba(212,234,220,0.35),0_0_0_52px_rgba(212,234,220,0.18)]" />
        <p className="relative text-[11px] font-bold uppercase tracking-[0.14em] text-[#13845d]">
          About SmartWaste AI
        </p>
        <h1 className="relative mt-1.5 text-2xl font-extrabold text-[#18352a] sm:text-3xl">
          Smarter visibility for a cleaner world.
        </h1>
        <p className="relative mt-2 max-w-2xl text-sm leading-relaxed text-[#5c7166]">
          SmartWaste AI applies object detection to localize and classify visible litter,
          helping campus cleaning teams, environmental clubs, and communities document waste
          faster.
        </p>
      </section>

      <div className="grid gap-5 md:grid-cols-2">
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">Model &amp; Dataset</h2>
          <p className="mt-2 text-sm leading-relaxed text-[#54665d]">
            The backend runs a custom-trained <strong>YOLOv8n</strong> detector at{" "}
            <code className="font-mono text-xs">640 × 640</code> resolution fine-tuned on the{" "}
            <strong>TACO (Trash Annotations in Context)</strong> dataset across six waste
            categories:
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            {WASTE_CLASSES.map((cls) => {
              const meta = getClassMeta(cls);
              return (
                <span
                  key={cls}
                  className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold"
                  style={{ backgroundColor: meta.bg, color: meta.color }}
                >
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: meta.color }}
                  />
                  {meta.label}
                </span>
              );
            })}
          </div>
        </section>

        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">System Architecture</h2>
          <ul className="mt-2 space-y-2 text-sm text-[#54665d]">
            <li>
              <strong>Frontend (Vercel):</strong> Next.js App Router + HTML5{" "}
              <code className="font-mono text-xs">&lt;canvas&gt;</code> overlay for 0 ms
              threshold filtering, camera capture, and PNG/CSV/JSON summary exports.
            </li>
            <li>
              <strong>AI Backend (Hugging Face Spaces):</strong> Dockerized FastAPI service
              (2 vCPU / 16 GB RAM) running ONNX Runtime CPU or Ultralytics YOLOv8.
            </li>
            <li>
              <strong>Configured API URL:</strong>{" "}
              <code className="rounded bg-[#f4f8f5] px-1.5 py-0.5 font-mono text-xs text-[#126846]">
                {getApiBaseUrl()}
              </code>
            </li>
          </ul>
        </section>
      </div>

      <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
        <h2 className="text-sm font-bold text-[#18352a]">
          Adding Your Trained Checkpoint
        </h2>
        <ol className="mt-3 list-decimal space-y-2 pl-5 text-sm text-[#54665d]">
          <li>
            Export your trained YOLOv8n weights to ONNX (recommended for fast CPU speed):{" "}
            <code className="rounded bg-[#f4f8f5] px-1.5 py-0.5 font-mono text-xs text-[#18352a]">
              yolo export model=best.pt format=onnx imgsz=640 simplify=True
            </code>
          </li>
          <li>
            Place <code className="font-mono text-xs">best.onnx</code> (or{" "}
            <code className="font-mono text-xs">best.pt</code>) inside{" "}
            <code className="font-mono text-xs">backend/models/</code> and push{" "}
            <code className="font-mono text-xs">backend/</code> to your Hugging Face Docker
            Space.
          </li>
          <li>
            Set <code className="font-mono text-xs">NEXT_PUBLIC_API_URL</code> in Vercel to
            your Space URL and add your Vercel domain to{" "}
            <code className="font-mono text-xs">ALLOWED_ORIGINS</code> in Space settings.
          </li>
        </ol>
      </section>
    </div>
  );
}
