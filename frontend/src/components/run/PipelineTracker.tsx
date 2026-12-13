"use client";

import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import { Eyebrow, panelClass } from "../ui";
import { PHASES, TERMINAL, type RunStream } from "./useRunStream";

const STEPS = [
  { key: "Ingestion", icon: "database", desc: "Upload, sample or LLM-generated data" },
  { key: "Profiling", icon: "fact_check", desc: "Target, column types, leakage checks" },
  { key: "Engineering", icon: "auto_fix_high", desc: "AI proposes features, CV decides" },
  { key: "Training", icon: "model_training", desc: "K-fold CV across 10 model families" },
  { key: "Tuning", icon: "tune", desc: "Optuna search, then ensembles" },
  { key: "Evaluation", icon: "verified", desc: "Holdout, threshold, curves" },
  { key: "Reporting", icon: "description", desc: "Model card and summary" },
];

function fmt(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

export default function PipelineTracker({ run, completedFromDb }: { run: RunStream; completedFromDb: boolean }) {
  const [now, setNow] = useState(() => Date.now());
  const running = !TERMINAL.includes(run.phase) && run.phase !== "Idle";
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [running]);

  const done = run.phase === "Completed" || (completedFromDb && run.phase === "Idle");
  const halted = run.phase === "Failed" || run.phase === "Cancelled";
  const cancelled = run.phase === "Cancelled";
  const currentIdx = PHASES.indexOf(halted ? run.lastActive : run.phase);
  const seen = (k: string) => k in run.phaseTimes;
  const laterSeen = (i: number) => STEPS.slice(i + 1).some((s) => seen(s.key)) || done;
  const hasHistory = Object.keys(run.phaseTimes).length > 0;
  const okModels = run.models.filter((m) => m.status === "ok").length;
  const total = run.models[run.models.length - 1]?.total;
  const kept = run.features.filter((f) => f.status === "kept").length;

  const sub: Record<string, string | undefined> = {
    Training: run.models.length ? `${run.models.length}${total ? `/${total}` : ""} models scored` : undefined,
    Engineering: run.features.length ? `${kept} kept of ${run.features.length} proposed` : undefined,
  };

  const completedCount = done ? STEPS.filter((s) => !hasHistory || seen(s.key)).length
    : STEPS.filter((s, i) => seen(s.key) && (PHASES.indexOf(s.key) < currentIdx || laterSeen(i))).length;

  return (
    <div className={`${panelClass} p-6 h-full flex flex-col`}>
      <div className="flex items-center justify-between mb-5">
        <div>
          <Eyebrow>Pipeline</Eyebrow>
          <div className="text-[15px] font-semibold text-[var(--color-on-background)] mt-1">
            {done ? "All stages complete" : halted ? `${run.phase} during ${run.lastActive}` : running ? `${run.phase}…` : "Waiting"}
          </div>
        </div>
        <div className="relative w-12 h-12">
          <svg viewBox="0 0 36 36" className="w-12 h-12 -rotate-90">
            <circle cx="18" cy="18" r="15.5" fill="none" stroke="rgba(0,0,0,0.07)" strokeWidth="3" />
            <motion.circle cx="18" cy="18" r="15.5" fill="none" stroke={halted && !cancelled ? "#dc3c3d" : halted ? "#8f8a81" : "#d4af37"} strokeWidth="3" strokeLinecap="round"
              strokeDasharray={97.4} initial={false} animate={{ strokeDashoffset: 97.4 * (1 - completedCount / STEPS.length) }} transition={{ duration: 0.6 }} />
          </svg>
          <div className="absolute inset-0 flex items-center justify-center text-[11px] font-bold tabular-nums">{completedCount}/{STEPS.length}</div>
        </div>
      </div>

      <ol className="relative flex-1 flex flex-col justify-between gap-1">
        {STEPS.map((step, i) => {
          const idx = PHASES.indexOf(step.key);
          const active = !done && !halted && run.phase === step.key;
          const failed = halted && run.lastActive === step.key;
          // With no event history (expired stream) a finished run's stages are simply complete, not skipped.
          const skipped = hasHistory && !seen(step.key) && laterSeen(i);
          const complete = done ? !skipped : (seen(step.key) && (idx < currentIdx || laterSeen(i))) && !failed;
          const pending = !active && !complete && !failed && !skipped;
          const start = run.phaseTimes[step.key];
          const nextStart = STEPS.slice(i + 1).map((s) => run.phaseTimes[s.key]).find(Boolean)
            ?? run.phaseTimes.Completed ?? run.phaseTimes.Failed ?? run.phaseTimes.Cancelled;
          const took = start ? (nextStart ?? (active ? now : undefined)) : undefined;
          return (
            <li key={step.key} className="relative flex items-center gap-4 py-1.5">
              {i < STEPS.length - 1 && (
                <span className="absolute left-[19px] top-[46px] bottom-[-14px] w-[2px] rounded-full bg-black/[0.06] overflow-hidden">
                  <motion.span className="absolute inset-x-0 top-0 bg-gradient-to-b from-[#d4af37] to-[#e9cf7c]"
                    initial={false} animate={{ height: complete ? "100%" : "0%" }} transition={{ duration: 0.5 }} />
                </span>
              )}
              <motion.div
                animate={active ? { boxShadow: ["0 0 0 0 rgba(212,175,55,0.35)", "0 0 0 10px rgba(212,175,55,0)"] } : { boxShadow: "0 0 0 0 rgba(0,0,0,0)" }}
                transition={active ? { repeat: Infinity, duration: 1.6 } : {}}
                className={`relative z-10 w-10 h-10 shrink-0 rounded-lg flex items-center justify-center transition-colors duration-500 ${
                  failed ? (cancelled ? "bg-[#5c5852] text-white" : "bg-[#dc3c3d] text-white")
                    : complete ? "bg-gradient-to-br from-[#f3e2a6] to-[#d4af37] text-white shadow-[0_6px_16px_-6px_rgba(212,175,55,0.9)]"
                      : active ? "bg-white text-[var(--color-primary)] ring-2 ring-[var(--color-primary)]"
                        : "bg-white/70 text-[var(--color-outline)] ring-1 ring-black/[0.06]"}`}>
                <span className={`material-symbols-outlined text-[19px] ${complete || failed ? "icon-fill" : ""} ${active ? "animate-pulse" : ""}`}>
                  {failed ? (cancelled ? "block" : "close") : complete ? "check" : step.icon}
                </span>
              </motion.div>
              <div className={`flex-1 min-w-0 transition-opacity ${pending || skipped ? "opacity-45" : ""}`}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className={`text-[14px] font-semibold ${active ? "text-[#9a7a17]" : failed && !cancelled ? "text-[#b33b3b]" : "text-[var(--color-on-background)]"}`}>{step.key}</span>
                  <span className="text-[11px] tabular-nums text-[var(--color-outline)] font-medium">
                    {skipped ? "skipped" : took && start ? fmt(took - start) : ""}
                  </span>
                </div>
                <div className="text-[12px] text-[var(--color-on-surface-variant)] truncate">
                  {sub[step.key] && (active || complete) ? <span className="text-[var(--color-on-background)] font-medium">{sub[step.key]}</span> : step.desc}
                </div>
                {step.key === "Training" && active && total && (
                  <div className="mt-1.5 h-1 rounded-full bg-black/[0.06] overflow-hidden">
                    <motion.div className="h-full bg-[var(--color-primary)]" animate={{ width: `${(run.models.length / total) * 100}%` }} />
                  </div>
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {okModels > 0 && <span className="sr-only">{okModels} models scored</span>}
    </div>
  );
}
