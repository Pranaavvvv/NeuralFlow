"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import Launcher, { type Dataset, type RunOptions } from "@/components/run/Launcher";
import LiveConsole from "@/components/run/LiveConsole";
import PipelineTracker from "@/components/run/PipelineTracker";
import ResultsView from "@/components/run/ResultsView";
import { TERMINAL, useRunStream } from "@/components/run/useRunStream";
import { Button, StatusPill, useEscape, useToast } from "@/components/ui";

type PreviewRow = Record<string, string | number | boolean | null>;
interface Experiment { id: string; status: string; objective: string; error?: string | null; duration_s?: number | null; created_at: string }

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

export default function HomePage() {
  const toast = useToast();
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [restored, setRestored] = useState(false);
  const [pendingGoal, setPendingGoal] = useState("");
  const [isStopping, setIsStopping] = useState(false);
  const [showTimeline, setShowTimeline] = useState(false);
  const [preview, setPreview] = useState<{ columns: string[]; rows: PreviewRow[] } | null>(null);

  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect */
    const saved = localStorage.getItem("neuralflow_sessionId");
    if (saved) setSessionId(saved);
    setRestored(true);
    /* eslint-enable react-hooks/set-state-in-effect */
  }, []);

  const run = useRunStream(sessionId);
  const closePreview = useCallback(() => setPreview(null), []);
  useEscape(closePreview, !!preview);
  const terminal = TERMINAL.includes(run.phase);

  const { data: experiment, refetch: refetchExperiment, isLoading: experimentLoading } = useQuery<Experiment | null>({
    queryKey: ["experiment-row", sessionId],
    enabled: !!sessionId,
    queryFn: async () => {
      const res = await fetch(`${API_BASE_URL}/api/v1/experiments/${sessionId}`);
      return res.ok ? (await res.json()).experiment : null;
    },
  });
  useEffect(() => { if (terminal) { refetchExperiment(); } }, [terminal, refetchExperiment]);

  // The database is authoritative once a run has finished; the replayed event stream only matters while it is live
  // (otherwise reopening a finished run flashes "running" while its history replays).
  const dbDone = ["completed", "failed", "cancelled"].includes(experiment?.status ?? "");
  const status = dbDone ? experiment!.status
    : run.phase === "Completed" ? "completed"
      : run.phase === "Failed" ? "failed"
        : run.phase === "Cancelled" ? "cancelled"
          : run.phase !== "Idle" ? "running"
            : experiment?.status ?? "queued";
  const completed = status === "completed";
  const running = status === "running" || status === "queued";

  const launch = async ({ goal, metric, target, dataset, options }: { goal: string; metric: string; target: string; dataset: Dataset | null; options: RunOptions }) => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/orchestrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: goal, target_metric: metric || undefined, target_column: target || undefined, session_id: dataset?.sessionId, options }),
      });
      const data = await res.json();
      if (!res.ok) {
        const detail = typeof data.detail === "string" ? data.detail : data.detail?.[0]?.msg ?? JSON.stringify(data.detail);
        toast({ tone: "error", title: "Run not started", body: detail });
        return;
      }
      setPendingGoal(goal);
      setShowTimeline(false);
      localStorage.setItem("neuralflow_sessionId", data.session_id);
      setSessionId(data.session_id);
    } catch {
      toast({ tone: "error", title: "API unreachable", body: `Could not reach ${API_BASE_URL}` });
    }
  };

  const stop = async () => {
    if (!sessionId) return;
    setIsStopping(true);
    try {
      await fetch(`${API_BASE_URL}/api/v1/stop/${sessionId}`, { method: "POST" });
      toast({ tone: "info", title: "Stopping", body: "The run halts at the next model or Optuna trial." });
    } catch {
      setIsStopping(false);
    }
  };

  const newRun = () => {
    localStorage.removeItem("neuralflow_sessionId");
    localStorage.removeItem("neuralflow_currentPhase");
    setSessionId(null);
    setIsStopping(false);
    setPendingGoal("");
  };

  const openPreview = async (sid: string) => {
    const res = await fetch(`${API_BASE_URL}/api/v1/dataset/preview/${sid}?rows=25`).catch(() => null);
    if (res?.ok) setPreview(await res.json());
    else toast({ tone: "error", title: "Preview unavailable", body: "The dataset for this run is not on disk yet." });
  };

  useEffect(() => { if (terminal) setIsStopping(false); }, [terminal]); // eslint-disable-line react-hooks/set-state-in-effect

  if (!restored || (sessionId && experimentLoading && run.phase === "Idle")) return null;
  const objective = experiment?.objective || pendingGoal || "Run";
  const showLive = !completed || showTimeline;

  return (
    <div className="flex flex-col h-full gap-4 md:gap-6 min-h-0 relative">
      <AnimatePresence mode="wait">
        {!sessionId ? (
          <Launcher key="launcher" onLaunch={launch} onPreview={openPreview} />
        ) : (
          <motion.div key="dashboard" initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, type: "spring", stiffness: 110, damping: 22 }}
            className="flex flex-col gap-5 flex-1 min-h-0 max-w-[1440px] mx-auto w-full px-1 md:px-4 py-2">

            {/* Run header */}
            <header className="flex flex-wrap items-center justify-between gap-4 pl-1">
              <div className="flex items-center gap-4 min-w-0">
                <div className={`relative w-12 h-12 shrink-0 rounded-lg flex items-center justify-center text-white ${completed ? "bg-gradient-to-br from-[#f3e2a6] to-[#d4af37]" : status === "failed" ? "bg-[#c94b4b]" : "bg-[var(--color-on-background)]"} shadow-[0_10px_24px_-10px_rgba(0,0,0,0.5)]`}>
                  <span className={`material-symbols-outlined icon-fill text-[24px] ${running ? "animate-pulse" : ""}`}>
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
                  <h1 className="text-[clamp(1.25rem,2vw,1.6rem)] font-semibold tracking-[-0.02em] text-[var(--color-on-background)] truncate mt-1">{objective}</h1>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {completed && (
                  <Button variant="ghost" icon={showTimeline ? "expand_less" : "timeline"} onClick={() => setShowTimeline((v) => !v)}>
                    {showTimeline ? "Hide timeline" : "Run timeline"}
                  </Button>
                )}
                {running && (
                  <Button variant="danger" icon="stop_circle" onClick={stop} disabled={isStopping}>{isStopping ? "Stopping…" : "Stop run"}</Button>
                )}
                <Button variant={running ? "ghost" : "primary"} icon="add" onClick={newRun}>New run</Button>
              </div>
            </header>

            {status === "failed" && experiment?.error && (
              <div className="rounded-xl border border-[#dc3c3d]/25 bg-[#dc3c3d]/[0.06] px-5 py-4 flex gap-3 text-[13px]">
                <span className="material-symbols-outlined text-[#dc3c3d]">error</span>
                <div><div className="font-semibold text-[#9b2525]">The run failed</div><div className="text-[var(--color-on-surface-variant)] mt-0.5 font-mono text-[12px] whitespace-pre-wrap">{experiment.error}</div></div>
              </div>
            )}

            <AnimatePresence initial={false}>
              {showLive && (
                <motion.div key="live" initial={completed ? { height: 0, opacity: 0 } : false} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}
                  transition={{ type: "spring", stiffness: 200, damping: 28 }} className="overflow-hidden shrink-0">
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:h-[600px]">
                    <div className="lg:col-span-4 xl:col-span-3 min-h-0"><PipelineTracker run={run} completedFromDb={completed} /></div>
                    <div className="lg:col-span-8 xl:col-span-9 min-h-0"><LiveConsole run={run} running={running} /></div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {completed && <ResultsView sessionId={sessionId} onPreview={() => openPreview(sessionId)} />}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Data preview */}
      <AnimatePresence>
        {preview && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setPreview(null)}
            className="fixed inset-0 z-[100] flex items-center justify-center p-4 md:p-8 bg-[#121110]/45 backdrop-blur-md">
            <motion.div initial={{ scale: 0.96, y: 16 }} animate={{ scale: 1, y: 0 }} exit={{ scale: 0.96, y: 16 }} onClick={(e) => e.stopPropagation()}
              transition={{ type: "spring", stiffness: 320, damping: 30 }}
              className="bg-white rounded-xl shadow-2xl w-full max-w-6xl max-h-[85vh] flex flex-col overflow-hidden">
              <div className="flex items-center justify-between px-6 py-4 border-b border-black/[0.06]">
                <div className="flex items-center gap-3">
                  <span className="material-symbols-outlined text-[var(--color-primary)]">table_view</span>
                  <div>
                    <div className="text-[15px] font-semibold">Dataset preview</div>
                    <div className="text-[12px] text-[var(--color-outline)]">First {preview.rows.length} rows · {preview.columns.length} columns</div>
                  </div>
                </div>
                <button onClick={() => setPreview(null)} className="w-9 h-9 rounded-lg hover:bg-black/5 flex items-center justify-center" aria-label="Close preview">
                  <span className="material-symbols-outlined">close</span>
                </button>
              </div>
              <div className="flex-1 overflow-auto custom-scrollbar">
                <table className="w-full text-[13px]">
                  <thead className="sticky top-0 bg-[#faf9f7] z-10">
                    <tr>
                      <th className="px-4 py-2.5 text-left text-[11px] text-[var(--color-outline)] font-semibold w-10">#</th>
                      {preview.columns.map((c) => <th key={c} className="px-4 py-2.5 text-left text-[11px] uppercase tracking-[0.08em] text-[var(--color-on-surface-variant)] font-semibold whitespace-nowrap">{c}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.rows.map((row, i) => (
                      <tr key={i} className="border-t border-black/[0.04] hover:bg-[var(--color-primary)]/[0.05]">
                        <td className="px-4 py-2 text-[var(--color-outline)] tabular-nums">{i + 1}</td>
                        {preview.columns.map((c) => (
                          <td key={c} className={`px-4 py-2 whitespace-nowrap max-w-[240px] truncate ${typeof row[c] === "number" ? "tabular-nums text-right" : ""}`} title={String(row[c])}>
                            {row[c] === null ? <span className="text-[var(--color-outline)] italic text-[12px]">null</span> : String(row[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
