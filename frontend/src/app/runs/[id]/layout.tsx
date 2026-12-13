"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import Link from "next/link";
import { useParams, usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { RunCtx, type ExperimentRow, type RunState } from "@/components/run/RunContext";
import { useResults } from "@/components/run/sections";
import { TERMINAL, useRunStream } from "@/components/run/useRunStream";
import { Button, StatusPill, useToast } from "@/components/ui";

function Elapsed({ from, to }: { from: number | null; to: number | null }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (to || !from) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [from, to]);
  if (!from) return null;
  const s = Math.max(0, Math.round(((to ?? now) - from) / 1000));
  return <span className="tabular-nums">{Math.floor(s / 60)}:{String(s % 60).padStart(2, "0")}</span>;
}

interface Tab { href: string; label: string; icon: string; needsResults: boolean }

function RunNavbar({ state, tabs }: { state: RunState; tabs: Tab[] }) {
  const pathname = usePathname();
  const router = useRouter();
  const toast = useToast();
  const { sessionId, run, experiment, status, running, completed } = state;
  const [stopping, setStopping] = useState(false);
  useEffect(() => { if (!running) setStopping(false); }, [running]); // eslint-disable-line react-hooks/set-state-in-effect

  const stop = async () => {
    setStopping(true);
    try {
      await fetch(`${API_BASE_URL}/api/v1/stop/${sessionId}`, { method: "POST" });
      toast({ tone: "info", title: "Stopping", body: "The run halts at the next model or Optuna trial." });
    } catch { setStopping(false); }
  };

  return (
    // Full-bleed: cancel the root layout's padding so the bar spans the whole viewport width.
    <div className="sticky top-0 z-40 -mt-8 -ml-24 -mr-4 md:-mr-8 mb-6 bg-[#faf9f7]/80 backdrop-blur-xl border-b border-black/[0.07] shadow-[0_10px_30px_-24px_rgba(0,0,0,0.45)]">
      <div className="pl-24 pr-4 md:pr-8">
        <div className="max-w-[1440px] mx-auto px-1 md:px-4">
          {/* identity row */}
          <div className="flex flex-wrap items-center justify-between gap-4 pt-5 pb-3">
            <div className="flex items-center gap-4 min-w-0">
              <Link href="/experiments" title="All experiments"
                className="w-9 h-9 shrink-0 rounded-lg flex items-center justify-center text-[var(--color-on-surface-variant)] hover:bg-black/5 hover:text-black">
                <span className="material-symbols-outlined text-[20px]">arrow_back</span>
              </Link>
              <div className={`w-11 h-11 shrink-0 rounded-lg flex items-center justify-center text-white shadow-[0_8px_18px_-10px_rgba(0,0,0,0.5)] ${completed ? "bg-gradient-to-br from-[#f3e2a6] to-[#d4af37]" : status === "failed" ? "bg-[#c94b4b]" : status === "cancelled" ? "bg-[#5c5852]" : "bg-[var(--color-on-background)]"}`}>
                <span className={`material-symbols-outlined icon-fill text-[22px] ${running ? "animate-pulse" : ""}`}>
                  {completed ? "verified" : status === "failed" ? "error" : status === "cancelled" ? "block" : "model_training"}
                </span>
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2.5 text-[12px] text-[var(--color-outline)] font-medium">
                  <StatusPill status={status} />
                  {(run.startedAt || experiment?.duration_s) && (
                    <span className="inline-flex items-center gap-1">
                      <span className="material-symbols-outlined text-[15px]">schedule</span>
                      {run.startedAt ? <Elapsed from={run.startedAt} to={run.endedAt} /> : `${Math.round(experiment!.duration_s!)}s`}
                    </span>
                  )}
                  <span className="font-mono hidden sm:inline" title={sessionId}>#{sessionId.slice(0, 8)}</span>
                </div>
                <h1 className="text-[clamp(1.15rem,1.8vw,1.45rem)] font-semibold tracking-[-0.02em] text-[var(--color-on-background)] truncate mt-0.5">
                  {experiment?.objective ?? "Run"}
                </h1>
              </div>
            </div>
            <div className="flex items-center gap-2">
              {running && <Button variant="danger" icon="stop_circle" onClick={stop} disabled={stopping}>{stopping ? "Stopping…" : "Stop run"}</Button>}
              <Button variant={running ? "ghost" : "primary"} icon="add" onClick={() => router.push("/")}>New run</Button>
            </div>
          </div>

          {/* tab row */}
          <nav className="flex items-end gap-1 overflow-x-auto custom-scrollbar -mb-px" aria-label="Run sections">
            {tabs.map((t) => {
              const active = pathname === t.href;
              const locked = t.needsResults && !completed;
              const inner = (
                <>
                  <span className={`material-symbols-outlined text-[18px] ${active ? "text-[var(--color-primary)]" : ""}`}>{locked ? "lock" : t.icon}</span>
                  {t.label}
                  {active && <motion.span layoutId="run-tab" className="absolute left-2 right-2 -bottom-px h-[2px] bg-[var(--color-primary)]" transition={{ type: "spring", stiffness: 450, damping: 36 }} />}
                </>
              );
              const cls = `relative inline-flex items-center gap-2 h-11 px-4 text-[13px] font-semibold whitespace-nowrap transition-colors`;
              return locked ? (
                <span key={t.href} title="Available when the run completes" className={`${cls} text-[var(--color-outline)]/60 cursor-not-allowed`}>{inner}</span>
              ) : (
                <Link key={t.href} href={t.href} aria-current={active ? "page" : undefined}
                  className={`${cls} rounded-t-md ${active ? "text-[var(--color-on-background)]" : "text-[var(--color-on-surface-variant)] hover:text-[var(--color-on-background)] hover:bg-black/[0.03]"}`}>
                  {inner}
                </Link>
              );
            })}
          </nav>
        </div>
      </div>
    </div>
  );
}

export default function RunLayout({ children }: { children: ReactNode }) {
  const { id: sessionId } = useParams<{ id: string }>();
  const run = useRunStream(sessionId);
  const terminal = TERMINAL.includes(run.phase);

  // The footer's emergency stop acts on the run that was opened last.
  useEffect(() => { localStorage.setItem("neuralflow_sessionId", sessionId); }, [sessionId]);

  const { data: experiment, refetch, isLoading } = useQuery<ExperimentRow | null>({
    queryKey: ["experiment-row", sessionId],
    queryFn: async () => {
      const res = await fetch(`${API_BASE_URL}/api/v1/experiments/${sessionId}`);
      return res.ok ? (await res.json()).experiment : null;
    },
  });
  useEffect(() => { if (terminal) refetch(); }, [terminal, refetch]);

  // The database is authoritative once a run has finished; the replayed event stream only matters while it is live.
  const dbDone = ["completed", "failed", "cancelled"].includes(experiment?.status ?? "");
  const status = (dbDone ? experiment!.status
    : run.phase === "Completed" ? "completed"
      : run.phase === "Failed" ? "failed"
        : run.phase === "Cancelled" ? "cancelled"
          : run.phase !== "Idle" ? "running"
            : experiment?.status ?? "queued") as RunState["status"];
  const completed = status === "completed";
  const running = status === "running" || status === "queued";
  const state: RunState = { sessionId, run, experiment, status, completed, running };

  const { data: results } = useResults(sessionId, completed);
  const supervised = (results?.experiment.task_type ?? experiment?.task_type) !== "clustering";
  const base = `/runs/${sessionId}`;
  const tabs: Tab[] = completed
    ? [
      { href: base, label: "Overview", icon: "space_dashboard", needsResults: true },
      { href: `${base}/models`, label: "Models", icon: "leaderboard", needsResults: true },
      ...(supervised ? [{ href: `${base}/evaluation`, label: "Evaluation", icon: "monitoring", needsResults: true }] : []),
      ...(supervised ? [{ href: `${base}/lab`, label: "Model lab", icon: "science", needsResults: true }] : []),
      { href: `${base}/monitor`, label: "Monitor", icon: "query_stats", needsResults: true },
      { href: `${base}/export`, label: "Ship it", icon: "rocket_launch", needsResults: true },
      { href: `${base}/pipeline`, label: "Pipeline", icon: "timeline", needsResults: false },
    ]
    : [
      { href: base, label: running ? "Live" : "Pipeline", icon: running ? "sensors" : "timeline", needsResults: false },
      { href: `${base}/models`, label: "Models", icon: "leaderboard", needsResults: true },
      { href: `${base}/evaluation`, label: "Evaluation", icon: "monitoring", needsResults: true },
      { href: `${base}/lab`, label: "Model lab", icon: "science", needsResults: true },
      { href: `${base}/monitor`, label: "Monitor", icon: "query_stats", needsResults: true },
      { href: `${base}/export`, label: "Ship it", icon: "rocket_launch", needsResults: true },
    ];

  if (isLoading && run.phase === "Idle") return null;
  return (
    <RunCtx.Provider value={state}>
      <div className="flex flex-col flex-1 min-h-0">
        <RunNavbar state={state} tabs={tabs} />
        <div className="max-w-[1440px] mx-auto w-full px-1 md:px-4">{children}</div>
      </div>
    </RunCtx.Provider>
  );
}
