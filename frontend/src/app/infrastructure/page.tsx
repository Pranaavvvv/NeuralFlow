"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import { TOOLTIP_STYLE } from "@/components/results/shared";
import { Eyebrow, LinkButton, PageHeader, Panel, PanelHeader, Stat } from "@/components/ui";

interface Metrics {
  cpu_usage: number; memory_usage: number; memory_used_gb: number; cpu_count: number;
  active_nodes: number | null; queued_runs: number | null; running_experiments: number;
}
interface Health { status: string; redis: boolean; version: string }
interface SysConfig { llm_enabled: boolean; version: string; search_presets: Record<string, { trials: number; top_k: number; budget_s: number }>; phases: string[] }

type Sample = { t: number; cpu: number; mem: number };
const HISTORY = 60;

function Gauge({ value, label, sub, color }: { value: number; label: string; sub: string; color: string }) {
  const r = 42, c = 2 * Math.PI * r;
  return (
    <div className="flex items-center gap-5">
      <div className="relative w-[104px] h-[104px] shrink-0">
        <svg viewBox="0 0 100 100" className="w-full h-full -rotate-90">
          <circle cx="50" cy="50" r={r} fill="none" stroke="rgba(0,0,0,0.06)" strokeWidth="8" />
          <motion.circle cx="50" cy="50" r={r} fill="none" stroke={color} strokeWidth="8" strokeLinecap="round" strokeDasharray={c}
            initial={false} animate={{ strokeDashoffset: c * (1 - Math.min(100, value) / 100) }} transition={{ duration: 0.8 }} />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-[22px] font-semibold tabular-nums tracking-tight">{value.toFixed(0)}<span className="text-[13px] text-[var(--color-outline)]">%</span></span>
        </div>
      </div>
      <div>
        <Eyebrow>{label}</Eyebrow>
        <div className="text-[13px] text-[var(--color-on-surface-variant)] mt-1">{sub}</div>
      </div>
    </div>
  );
}

function Node({ icon, title, sub, state, delay = 0 }: { icon: string; title: string; sub: string; state: "ok" | "warn" | "down" | "idle"; delay?: number }) {
  const tone = { ok: ["#0aac23", "Healthy"], warn: ["#f18a59", "Degraded"], down: ["#dc3c3d", "Unreachable"], idle: ["#8f8a81", "Idle"] }[state];
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay }}
      className="relative z-10 flex-1 min-w-[150px] rounded-xl bg-white/85 border border-black/[0.05] p-4 shadow-[0_14px_30px_-22px_rgba(0,0,0,0.5)]">
      <div className="flex items-center justify-between">
        <span className="w-10 h-10 rounded-lg bg-[var(--color-on-background)] text-white flex items-center justify-center">
          <span className="material-symbols-outlined text-[20px]">{icon}</span>
        </span>
        <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold" style={{ color: tone[0] }}>
          <span className="relative flex w-2 h-2">
            {state === "ok" && <span className="absolute inset-0 rounded-full animate-ping opacity-60" style={{ background: tone[0] }} />}
            <span className="relative w-2 h-2 rounded-full" style={{ background: tone[0] }} />
          </span>
          <span className="text-[var(--color-on-surface-variant)]">{tone[1]}</span>
        </span>
      </div>
      <div className="text-[14px] font-semibold mt-3">{title}</div>
      <div className="text-[12px] text-[var(--color-on-surface-variant)] mt-0.5">{sub}</div>
    </motion.div>
  );
}

function Flow({ active }: { active: boolean }) {
  return (
    <div className="hidden lg:flex items-center w-10 shrink-0 relative">
      <div className="h-[2px] w-full bg-black/[0.08] rounded-full overflow-hidden">
        {active && <motion.div className="h-full w-1/2 bg-gradient-to-r from-transparent via-[#d4af37] to-transparent"
          animate={{ x: ["-100%", "200%"] }} transition={{ repeat: Infinity, duration: 1.4, ease: "linear" }} />}
      </div>
    </div>
  );
}

export default function InfrastructurePage() {
  const [history, setHistory] = useState<Sample[]>([]);
  const { data: m } = useQuery<Metrics>({
    queryKey: ["infra-metrics"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/infrastructure/metrics`)).json(),
    refetchInterval: 2500,
  });
  const { data: health, isError: apiDown } = useQuery<Health>({
    queryKey: ["health"],
    queryFn: async () => { const r = await fetch(`${API_BASE_URL}/health`); if (!r.ok) throw new Error(); return r.json(); },
    refetchInterval: 5000,
  });
  const { data: sys } = useQuery<SysConfig>({
    queryKey: ["system-config"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/system/config`)).json(),
    staleTime: Infinity,
  });

  useEffect(() => {
    if (!m) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setHistory((h) => [...h.slice(-(HISTORY - 1)), { t: Date.now(), cpu: m.cpu_usage, mem: m.memory_usage }]);
  }, [m]);

  const workers = m?.active_nodes;
  const workerState = workers == null ? "warn" : workers > 0 ? "ok" : "down";
  const busy = (m?.running_experiments ?? 0) > 0;
  const overall = apiDown ? "API unreachable" : !health?.redis ? "Redis unavailable" : workerState === "ok" ? "All systems operational" : workers == null ? "Worker status unknown" : "No worker connected";
  const overallOk = !apiDown && health?.redis && workerState === "ok";

  return (
    <div className="max-w-[1320px] w-full mx-auto px-1 md:px-4 py-4 pb-24">
      <PageHeader eyebrow="Operations" title="Infrastructure"
        description="The services behind every run: the API, the Redis broker and event stream, and the Celery workers that execute the LangGraph pipeline."
        actions={<>
          <span className={`inline-flex items-center gap-2 h-10 px-4 rounded-lg text-[13px] font-semibold ${overallOk ? "bg-[#0aac23]/10 text-[#13692a]" : "bg-[#f18a59]/12 text-[#8a4a1f]"}`}>
            <span className="material-symbols-outlined icon-fill text-[18px]">{overallOk ? "check_circle" : "warning"}</span>{overall}
          </span>
          <LinkButton href={`${API_BASE_URL}/docs`} external icon="api">API docs</LinkButton>
        </>} />

      {/* system map */}
      <Panel className="p-7 mb-5">
        <PanelHeader icon="account_tree" tone="ink" title="System map" subtitle="How a run travels: the API enqueues it, a worker executes the graph, and every event streams back over Redis to this UI." />
        <div className="flex flex-col lg:flex-row items-stretch gap-3 lg:gap-0">
          <Node icon="web" title="Next.js UI" sub="this dashboard" state="ok" />
          <Flow active={!apiDown} />
          <Node icon="api" title="FastAPI" sub={apiDown ? "not responding" : `v${health?.version ?? sys?.version ?? "?"} · REST + WebSocket`} state={apiDown ? "down" : "ok"} delay={0.05} />
          <Flow active={!!health?.redis} />
          <Node icon="database" title="Redis" sub={health?.redis ? `broker · ${m?.queued_runs ?? 0} queued` : "unreachable (in-memory fallback)"} state={health?.redis ? "ok" : "warn"} delay={0.1} />
          <Flow active={workerState === "ok"} />
          <Node icon="dns" title="Celery workers" sub={workers == null ? "ping unavailable" : `${workers} online · ${m?.running_experiments ?? 0} running`} state={workerState as "ok" | "warn" | "down"} delay={0.15} />
          <Flow active={busy} />
          <Node icon="hub" title="LangGraph pipeline" sub={busy ? "executing a run" : `${(sys?.phases?.length ?? 9) - 2} stages`} state={busy ? "ok" : "idle"} delay={0.2} />
        </div>
      </Panel>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-5">
        <Stat label="Workers" value={workers ?? "–"} icon="dns" sub={workers == null ? "inspect ping timed out" : "answering pings"} accent />
        <Stat label="Queued runs" value={m?.queued_runs ?? "–"} icon="queue" sub="waiting in the Celery queue" />
        <Stat label="Running" value={m?.running_experiments ?? "–"} icon="model_training" sub="experiments in progress" />
        <Stat label="LLM agents" value={sys ? (sys.llm_enabled ? "On" : "Off") : "–"} icon="psychology" sub={sys?.llm_enabled ? "OpenRouter key configured" : "heuristic fallbacks in use"} />
      </div>

      <div className="grid lg:grid-cols-[1fr_1.6fr] gap-5">
        <Panel className="p-7">
          <PanelHeader icon="memory" title="Host resources" subtitle={`${m?.cpu_count ?? "?"} logical cores · ${m ? m.memory_used_gb.toFixed(1) : "?"} GB memory in use`} />
          <div className="flex flex-col gap-6">
            <Gauge value={m?.cpu_usage ?? 0} label="CPU" sub="All cores, averaged since the last sample" color="#257de0" />
            <Gauge value={m?.memory_usage ?? 0} label="Memory" sub={`${m ? m.memory_used_gb.toFixed(1) : "?"} GB used`} color="#d4af37" />
          </div>
        </Panel>
        <Panel className="p-7">
          <PanelHeader icon="monitoring" title="Live load" subtitle={`Sampled every 2.5s while this page is open · last ${Math.round((history.length * 2.5) / 60 * 10) / 10} min`} />
          {[{ key: "cpu" as const, label: "CPU", color: "#257de0" }, { key: "mem" as const, label: "Memory", color: "#d4af37" }].map((s) => (
            <div key={s.key} className="mb-4 last:mb-0">
              <div className="flex items-baseline justify-between mb-1">
                <span className="text-[12px] font-semibold text-[var(--color-on-surface-variant)]">{s.label}</span>
                <span className="text-[13px] font-semibold tabular-nums">{history.length ? history[history.length - 1][s.key].toFixed(1) : "–"}%</span>
              </div>
              <ResponsiveContainer width="100%" height={92}>
                <AreaChart data={history} margin={{ top: 4, right: 0, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id={`g-${s.key}`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={s.color} stopOpacity={0.28} />
                      <stop offset="100%" stopColor={s.color} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <YAxis domain={[0, 100]} hide />
                  <Tooltip contentStyle={TOOLTIP_STYLE} labelFormatter={() => ""} formatter={(v) => [`${Number(v).toFixed(1)}%`, s.label]} />
                  <Area type="monotone" dataKey={s.key} stroke={s.color} strokeWidth={2} fill={`url(#g-${s.key})`} isAnimationActive={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ))}
        </Panel>
      </div>

      {sys?.search_presets && (
        <Panel className="p-7 mt-5">
          <PanelHeader icon="tune" title="Search presets" subtitle="What each search depth in the launcher's run options means on this deployment." />
          <div className="grid md:grid-cols-3 gap-3">
            {Object.entries(sys.search_presets).map(([k, p]) => (
              <div key={k} className="rounded-xl bg-white/70 border border-black/[0.05] p-5">
                <div className="text-[15px] font-semibold capitalize">{k}</div>
                <dl className="mt-3 space-y-1.5 text-[13px]">
                  <div className="flex justify-between"><dt className="text-[var(--color-on-surface-variant)]">Optuna trials</dt><dd className="font-semibold tabular-nums">{p.trials}</dd></div>
                  <div className="flex justify-between"><dt className="text-[var(--color-on-surface-variant)]">Models tuned</dt><dd className="font-semibold tabular-nums">top {p.top_k}</dd></div>
                  <div className="flex justify-between"><dt className="text-[var(--color-on-surface-variant)]">Time budget</dt><dd className="font-semibold tabular-nums">{Math.round(p.budget_s / 60)} min</dd></div>
                </dl>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}
