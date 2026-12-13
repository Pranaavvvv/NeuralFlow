"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AXIS_TICK, GRID, Legend, SERIES, TOOLTIP_STYLE, fmt } from "@/components/results/shared";

interface Experiment {
  id: string; objective: string; status: string; created_at: string; best_model?: string | null;
  holdout_score?: number | null; metric?: string; task_type?: string; target_column?: string;
}

interface Comparison {
  experiment: Experiment & { n_rows?: number; duration_s?: number; score?: number };
  task_type: string | null; target: string | null; features: string[]; dropped: Record<string, string>; warnings: string[];
  engineered: { name: string; expression: string }[];
  tuning: { model_name?: string; best_parameters?: Record<string, unknown>; cv_score?: number; metric?: string; n_trials?: number;
    improved?: boolean; threshold?: number | null; class_weighted?: boolean; ensembles?: { model_name: string; selected: boolean }[] };
  holdout: Record<string, number>;
  baseline: { metric: string; dummy: number; model: number } | null;
  top_features: string[];
  leaderboard: { model_name: string; cv_mean: number }[];
}

const BASELINE_GRAY = "#b4b0a8";
const label = (c: Comparison, i: number) => `#${i + 1} ${c.target ?? "clusters"}`;

export default function ComparePage() {
  const [selected, setSelected] = useState<string[]>([]);
  const { data: experiments = [] } = useQuery<Experiment[]>({
    queryKey: ["experiments"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/experiments`)).json(),
  });
  const completed = experiments.filter((e) => e.status === "completed");
  const { data: rows, isFetching } = useQuery<Comparison[]>({
    queryKey: ["compare", selected],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/compare?ids=${selected.join(",")}`)).json(),
    enabled: selected.length >= 2,
  });

  const toggle = (id: string) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length >= 4 ? s : [...s, id]));

  const metrics = rows ? [...new Set(rows.flatMap((r) => Object.keys(r.holdout)))].filter((m) => m !== "threshold") : [];
  const sameMetric = rows && new Set(rows.map((r) => r.baseline?.metric)).size === 1;
  const lift = (r: Comparison) => (r.baseline ? r.baseline.model - r.baseline.dummy : null);
  const lowerIsBetter = (m: string) => m === "rmse" || m === "mae";
  const best = (m: string) => {
    if (!rows) return null;
    const vals = rows.map((r) => r.holdout[m]).filter((v) => typeof v === "number");
    if (vals.length < 2) return null;
    return lowerIsBetter(m) ? Math.min(...vals) : Math.max(...vals);
  };

  const fields: { name: string; render: (r: Comparison) => React.ReactNode }[] = [
    { name: "Goal", render: (r) => <span className="text-[var(--color-on-surface-variant)]">{r.experiment.objective}</span> },
    { name: "Task / target", render: (r) => <>{r.task_type} · <code>{r.target ?? "-"}</code></> },
    { name: "Rows · run time", render: (r) => <>{r.experiment.n_rows?.toLocaleString() ?? "-"} · {Math.round(r.experiment.duration_s ?? 0)}s</> },
    { name: "Deployed model", render: (r) => <b>{r.tuning.model_name ?? "-"}</b> },
    { name: `CV score`, render: (r) => <>{fmt(r.tuning.cv_score, 4)} <span className="text-[var(--color-outline)]">{r.tuning.metric}</span></> },
    { name: "Holdout vs naive baseline", render: (r) => r.baseline
      ? <><b>{fmt(r.baseline.model, 4)}</b> vs {fmt(r.baseline.dummy, 4)} <span className="text-[var(--color-outline)]">({r.baseline.metric}, lift {fmt(lift(r), 4)})</span></>
      : "-" },
    { name: "Tuning", render: (r) => r.tuning.n_trials ? <>{r.tuning.n_trials} trials, {r.tuning.improved ? "tuned params kept" : "defaults kept"}</> : "-" },
    { name: "Parameters", render: (r) => <code className="text-[11px] break-all">{JSON.stringify(r.tuning.best_parameters ?? {})}</code> },
    { name: "Imbalance handling", render: (r) => <>{r.tuning.class_weighted ? "class weights" : "none"}{r.tuning.threshold != null && <>, threshold {r.tuning.threshold.toFixed(2)}</>}</> },
    { name: "Engineered features", render: (r) => r.engineered.length
      ? <ul className="space-y-0.5">{r.engineered.map((e) => <li key={e.name}><code className="text-[11px]">{e.expression}</code></li>)}</ul> : "none kept" },
    { name: "Top drivers", render: (r) => r.top_features.slice(0, 5).join(", ") || "-" },
    { name: "Input features", render: (r) => <>{r.features.length} columns</> },
    { name: "Dropped columns", render: (r) => Object.keys(r.dropped).length ? Object.keys(r.dropped).join(", ") : "none" },
    { name: "Top 3 candidates (CV)", render: (r) => r.leaderboard.slice(0, 3).map((l) => `${l.model_name} ${fmt(l.cv_mean, 3)}`).join(" · ") },
  ];

  return (
    <div className="flex flex-col gap-6 pb-12">
      <div>
        <h1 className="text-4xl font-bold text-[var(--color-on-surface)] mb-2" style={{ letterSpacing: "-0.02em" }}>Compare experiments</h1>
        <p className="text-base text-[var(--color-on-surface-variant)] max-w-2xl leading-6">
          Pick 2 to 4 completed runs to see their models, scores, parameters and features side by side.
        </p>
      </div>

      <div className="bg-white/50 backdrop-blur-xl rounded-[32px] p-6 border border-white shadow-[0_8px_32px_rgba(0,0,0,0.03)]">
        {completed.length === 0 && <div className="text-[14px] text-[var(--color-outline)]">No completed experiments yet.</div>}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {completed.map((e) => {
            const on = selected.includes(e.id);
            const n = selected.indexOf(e.id);
            return (
              <button key={e.id} onClick={() => toggle(e.id)}
                className={`text-left p-4 rounded-2xl border transition-all ${on ? "border-[var(--color-primary)] bg-white shadow-md" : "border-[var(--color-outline-variant)]/40 bg-white/60 hover:bg-white"}`}>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[13px] font-bold truncate">{e.objective}</span>
                  <span className={`material-symbols-outlined text-[20px] ${on ? "text-[var(--color-primary)] icon-fill" : "text-[var(--color-outline)]"}`}>
                    {on ? "check_box" : "check_box_outline_blank"}
                  </span>
                </div>
                <div className="text-[12px] text-[var(--color-outline)] font-medium mt-1">
                  {on && <b className="text-[var(--color-on-background)]">#{n + 1} · </b>}
                  {e.best_model ?? "-"} · {e.metric} {fmt(e.holdout_score, 4)} · {new Date(e.created_at).toLocaleDateString()}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {selected.length < 2 && <div className="text-[14px] text-[var(--color-outline)] font-medium">Select at least two runs.</div>}
      {isFetching && <div className="text-[14px] text-[var(--color-outline)] font-medium">Loading…</div>}

      {rows && selected.length >= 2 && Array.isArray(rows) && (
        <>
          {sameMetric && (
            <div className="bg-white/50 backdrop-blur-xl rounded-[32px] p-8 border border-white shadow-[0_8px_32px_rgba(0,0,0,0.03)]">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-[17px] font-bold">Holdout {rows[0].baseline?.metric} vs naive baseline</h3>
                <Legend items={[{ label: "Model", color: SERIES[0] }, { label: "Naive baseline", color: BASELINE_GRAY }]} />
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={rows.map((r, i) => ({ name: label(r, i), model: r.baseline?.model, baseline: r.baseline?.dummy }))}
                  margin={{ top: 5, right: 10, left: -10, bottom: 0 }} barGap={2}>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="name" tick={AXIS_TICK} />
                  <YAxis tick={AXIS_TICK} domain={[0, "auto"]} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(0,0,0,0.03)" }} formatter={(v) => fmt(Number(v), 4)} />
                  <Bar dataKey="model" name="Model" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={48} isAnimationActive={false} />
                  <Bar dataKey="baseline" name="Naive baseline" fill={BASELINE_GRAY} radius={[4, 4, 0, 0]} maxBarSize={48} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          <div className="bg-white/50 backdrop-blur-xl rounded-[32px] p-6 border border-white shadow-[0_8px_32px_rgba(0,0,0,0.03)] overflow-x-auto">
            <table className="w-full text-[13px] align-top">
              <thead>
                <tr>
                  <th className="text-left w-44 py-2" />
                  {rows.map((r, i) => <th key={r.experiment.id} className="text-left py-2 px-3 text-[14px]">{label(r, i)}</th>)}
                </tr>
              </thead>
              <tbody>
                {fields.map((f) => (
                  <tr key={f.name} className="border-t border-[var(--color-outline-variant)]/30">
                    <th className="text-left py-2.5 pr-3 text-[11px] uppercase tracking-wide text-[var(--color-outline)] font-bold align-top">{f.name}</th>
                    {rows.map((r) => <td key={r.experiment.id} className="py-2.5 px-3 align-top">{f.render(r)}</td>)}
                  </tr>
                ))}
                {metrics.map((m) => {
                  const b = best(m);
                  return (
                    <tr key={m} className="border-t border-[var(--color-outline-variant)]/30">
                      <th className="text-left py-2.5 pr-3 text-[11px] uppercase tracking-wide text-[var(--color-outline)] font-bold">holdout {m}</th>
                      {rows.map((r) => {
                        const v = r.holdout[m];
                        const isBest = b !== null && v === b;
                        return (
                          <td key={r.experiment.id} className="py-2.5 px-3 font-mono">
                            {typeof v === "number" ? v.toFixed(4) : "-"}
                            {isBest && <span className="ml-2 text-[10px] font-sans font-bold uppercase text-[var(--color-primary)]">best</span>}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {!sameMetric && <p className="text-[12px] text-[var(--color-outline)] font-medium mt-3">These runs optimise different metrics, so only like-for-like rows are directly comparable.</p>}
          </div>
        </>
      )}
    </div>
  );
}
