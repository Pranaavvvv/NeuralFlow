"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import type { LogKind, LogLine, RunStream } from "./useRunStream";

const FILTERS: { key: string; label: string; kinds: LogKind[] }[] = [
  { key: "all", label: "All", kinds: [] },
  { key: "agent", label: "Agent", kinds: ["agent"] },
  { key: "models", label: "Models", kinds: ["model"] },
  { key: "issues", label: "Issues", kinds: ["warn", "error"] },
];

const KIND: Record<LogKind, { color: string; icon: string }> = {
  phase: { color: "#e9cf7c", icon: "flag" },
  event: { color: "#7cb7f2", icon: "radio_button_checked" },
  log: { color: "rgba(255,255,255,0.35)", icon: "chevron_right" },
  agent: { color: "#c9a6ff", icon: "auto_fix_high" },
  model: { color: "#6fd3a8", icon: "model_training" },
  warn: { color: "#f6b26b", icon: "warning" },
  error: { color: "#ff7b7b", icon: "error" },
};

const lowerIsBetter = (m?: string) => m === "rmse" || m === "mae";

function Line({ l }: { l: LogLine }) {
  const k = KIND[l.kind];
  if (l.kind === "phase") {
    return (
      <div className="flex items-center gap-3 pt-3 pb-1">
        <span className="h-px flex-1 bg-gradient-to-r from-transparent to-white/15" />
        <span className="text-[10px] uppercase tracking-[0.2em] font-bold" style={{ color: k.color }}>{l.msg}</span>
        <span className="text-[10px] text-white/25 tabular-nums">{l.time}</span>
        <span className="h-px flex-1 bg-gradient-to-l from-transparent to-white/15" />
      </div>
    );
  }
  return (
    <div className="group flex gap-3 px-2 py-[3px] rounded-md hover:bg-white/[0.04]">
      <span className="text-white/25 shrink-0 tabular-nums text-[11px] pt-[2px] select-none">{l.time}</span>
      <span className="material-symbols-outlined text-[14px] pt-[2px] shrink-0" style={{ color: k.color }}>{k.icon}</span>
      <span className="min-w-0 break-words whitespace-pre-wrap">
        {l.node && <span className="mr-2 text-[10px] uppercase tracking-wider font-bold px-1.5 py-[1px] rounded bg-white/[0.07] text-white/60">{l.node}</span>}
        <span className={l.kind === "error" ? "text-[#ffb0b0]" : l.kind === "warn" ? "text-[#fbd3a6]" : "text-white/85"}>{l.msg}</span>
      </span>
    </div>
  );
}

export default function LiveConsole({ run, running }: { run: RunStream; running: boolean }) {
  const [filter, setFilter] = useState("all");
  const [follow, setFollow] = useState(true);
  const scroller = useRef<HTMLDivElement>(null);

  const shown = useMemo(() => {
    const f = FILTERS.find((x) => x.key === filter)!;
    return f.kinds.length ? run.logs.filter((l) => f.kinds.includes(l.kind)) : run.logs;
  }, [run.logs, filter]);
  const counts = useMemo(() => Object.fromEntries(FILTERS.map((f) => [f.key, f.kinds.length ? run.logs.filter((l) => f.kinds.includes(l.kind)).length : run.logs.length])), [run.logs]);

  useEffect(() => {
    const el = scroller.current;
    if (el && follow) el.scrollTop = el.scrollHeight;
  }, [shown, follow]);

  const metric = run.models.find((m) => m.metric)?.metric;
  const ranked = useMemo(() => {
    const ok = run.models.filter((m) => m.status === "ok" && m.score != null);
    return ok.sort((a, b) => (lowerIsBetter(metric) ? a.score! - b.score! : b.score! - a.score!));
  }, [run.models, metric]);
  const failed = run.models.filter((m) => m.status !== "ok");
  const scores = ranked.map((m) => m.score!);
  const lo = Math.min(...scores), hi = Math.max(...scores);
  const width = (s: number) => {
    if (hi === lo) return 100;
    const t = (s - lo) / (hi - lo);
    return 28 + 72 * (lowerIsBetter(metric) ? 1 - t : t);
  };

  return (
    <div className="relative h-full min-h-[460px] rounded-xl overflow-hidden flex flex-col bg-[#15151a] shadow-[0_30px_60px_-30px_rgba(0,0,0,0.6)] ring-1 ring-black/10">
      <div className="absolute inset-0 pointer-events-none bg-[radial-gradient(120%_60%_at_100%_0%,rgba(212,175,55,0.14),transparent_60%)]" />
      {/* header */}
      <div className="relative flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-white/[0.06]">
        <div className="flex items-center gap-3">
          <span className="relative flex h-2.5 w-2.5">
            {running && <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#6fd3a8] opacity-60" />}
            <span className={`relative inline-flex rounded-full h-2.5 w-2.5 ${running ? "bg-[#6fd3a8]" : run.connected ? "bg-white/30" : "bg-[#ff7b7b]"}`} />
          </span>
          <span className="text-white text-[13px] font-semibold tracking-wide">Live telemetry</span>
          <span className="text-white/35 text-[12px] tabular-nums">{run.logs.length} events</span>
        </div>
        <div className="flex p-0.5 rounded-lg bg-white/[0.06]">
          {FILTERS.map((f) => (
            <button key={f.key} onClick={() => setFilter(f.key)}
              className={`relative px-3 h-7 rounded-md text-[11px] font-semibold transition-colors ${filter === f.key ? "text-black" : "text-white/55 hover:text-white"}`}>
              {filter === f.key && <motion.span layoutId="console-filter" className="absolute inset-0 rounded-md bg-[#e9cf7c]" transition={{ type: "spring", stiffness: 400, damping: 32 }} />}
              <span className="relative">{f.label}{counts[f.key] ? <span className="ml-1 opacity-60 tabular-nums">{counts[f.key]}</span> : null}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="relative flex-1 min-h-0 grid grid-cols-1 xl:grid-cols-[1fr_300px]">
        {/* log */}
        <div className="relative min-h-0">
          <div ref={scroller} onScroll={(e) => { const el = e.currentTarget; setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 40); }}
            className="absolute inset-0 overflow-y-auto custom-scrollbar px-3 py-3 font-mono text-[12.5px] leading-[1.65]">
            {shown.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-white/30 gap-3">
                <span className="material-symbols-outlined text-[40px]">{running ? "hourglass_top" : "terminal"}</span>
                <span className="text-[12px] tracking-wide text-center max-w-xs leading-relaxed">{running ? "Waiting for the worker…" : filter === "all" ? "This run's live log has expired (events are kept for 7 days). Its reports are still available in the other tabs." : "Nothing in this filter"}</span>
              </div>
            ) : shown.map((l) => <Line key={l.id} l={l} />)}
            {running && filter === "all" && (
              <div className="flex gap-2 items-center px-2 pt-1 text-white/40">
                <span className="w-1.5 h-3.5 bg-[#e9cf7c] animate-pulse" />
              </div>
            )}
          </div>
          <AnimatePresence>
            {!follow && (
              <motion.button initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }}
                onClick={() => setFollow(true)}
                className="absolute bottom-4 left-1/2 -translate-x-1/2 inline-flex items-center gap-1 h-8 px-3.5 rounded-lg bg-[#e9cf7c] text-black text-[12px] font-semibold shadow-lg">
                <span className="material-symbols-outlined text-[16px]">arrow_downward</span>Jump to latest
              </motion.button>
            )}
          </AnimatePresence>
        </div>

        {/* model race */}
        <aside className="hidden xl:flex flex-col min-h-0 border-l border-white/[0.06] bg-white/[0.02]">
          <div className="px-5 pt-4 pb-2 flex items-baseline justify-between">
            <span className="text-white/90 text-[12px] font-semibold uppercase tracking-[0.14em]">Model race</span>
            <span className="text-white/35 text-[11px]">{metric ? `CV ${metric}` : "cross-validation"}</span>
          </div>
          <div className="flex-1 overflow-y-auto custom-scrollbar px-4 pb-4 space-y-1.5">
            {ranked.length === 0 && failed.length === 0 && (
              <div className="text-white/30 text-[12px] px-1 pt-6 text-center leading-relaxed">Scores appear here as each model finishes cross-validation.</div>
            )}
            <AnimatePresence initial={false}>
              {ranked.map((m, i) => (
                <motion.div key={m.model_name} layout initial={{ opacity: 0, x: 12 }} animate={{ opacity: 1, x: 0 }}
                  transition={{ type: "spring", stiffness: 380, damping: 32 }}
                  className={`relative rounded-xl px-3 py-2 overflow-hidden ${i === 0 ? "bg-[#e9cf7c]/10 ring-1 ring-[#e9cf7c]/40" : "bg-white/[0.03]"}`}>
                  <motion.div className="absolute inset-y-0 left-0 bg-white/[0.05]" initial={false} animate={{ width: `${width(m.score!)}%` }} transition={{ duration: 0.5 }} />
                  <div className="relative flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 min-w-0">
                      <span className={`text-[11px] w-4 tabular-nums font-bold ${i === 0 ? "text-[#e9cf7c]" : "text-white/35"}`}>{i + 1}</span>
                      <span className="text-[12.5px] text-white/90 font-medium truncate">{m.model_name}</span>
                    </span>
                    <span className="text-[12px] tabular-nums text-white font-semibold">{m.score!.toFixed(4)}</span>
                  </div>
                  <div className="relative flex justify-between pl-6 text-[10.5px] text-white/35 tabular-nums">
                    <span>± {m.cv_std != null ? m.cv_std.toFixed(4) : "-"}</span>
                    <span>{m.fit_seconds != null ? `${m.fit_seconds.toFixed(1)}s` : ""}</span>
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>
            {failed.map((m) => (
              <div key={m.model_name} className="flex items-center justify-between rounded-xl px-3 py-2 bg-white/[0.02] text-[12px]" title={m.error}>
                <span className="text-white/40 line-through truncate">{m.model_name}</span>
                <span className="text-[#f6b26b] text-[10.5px] uppercase tracking-wide">{m.status}</span>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}
