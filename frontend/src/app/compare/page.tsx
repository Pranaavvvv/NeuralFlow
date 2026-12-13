"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AXIS_TICK, GRID, Legend, SERIES, TOOLTIP_STYLE, fmt } from "@/components/results/shared";
import { EmptyState, LinkButton, PageHeader, Panel, PanelHeader, Skeleton, panelClass, relativeTime } from "@/components/ui";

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
  return <Suspense fallback={null}><Compare /></Suspense>;
}

function Compare() {
  const params = useSearchParams();
  const [selected, setSelected] = useState<string[]>(() => (params.get("ids") ?? "").split(",").filter(Boolean).slice(0, 4));
  const { data: experiments = [], isLoading } = useQuery<Experiment[]>({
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
    <div className="max-w-[1320px] w-full mx-auto px-1 md:px-4 py-4 pb-24 flex flex-col gap-5">
      <PageHeader eyebrow="Analysis" title="Compare experiments"
        description="Pick two to four completed runs to see their models, holdout scores, parameters and features side by side."
        actions={<LinkButton href="/experiments" icon="science">All experiments</LinkButton>} />

      {isLoading ? <Skeleton className="h-[140px] !rounded-xl" /> : completed.length < 2 ? (
        <EmptyState icon="compare_arrows" title="Need at least two completed runs" body="Run the same goal with different options (search depth, feature agent, ensembles) and compare what changed."
          action={<LinkButton href="/" variant="gold" icon="add">Start a run</LinkButton>} />
      ) : (
        <Panel className="p-5">
          <div className="flex items-center justify-between px-2 pb-3">
            <span className="text-[13px] font-semibold">Runs <span className="text-[var(--color-outline)] font-medium">· {selected.length}/4 selected</span></span>
            {selected.length > 0 && <button onClick={() => setSelected([])} className="text-[12px] font-semibold text-[var(--color-on-surface-variant)] hover:text-black">Clear</button>}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
            {completed.map((e) => {
              const on = selected.includes(e.id);
              const n = selected.indexOf(e.id);
              return (
                <button key={e.id} onClick={() => toggle(e.id)} aria-pressed={on}
                  className={`group text-left p-4 rounded-lg border transition-all ${on ? "border-[var(--color-primary)]/60 bg-white shadow-[0_12px_28px_-16px_rgba(212,175,55,0.9)]" : "border-black/[0.05] bg-white/50 hover:bg-white/90"}`}>
                  <div className="flex items-start gap-3">
                    <span className={`w-7 h-7 shrink-0 rounded-lg flex items-center justify-center text-[12px] font-bold transition-colors ${on ? "bg-[var(--color-primary)] text-white" : "bg-black/[0.05] text-[var(--color-outline)] group-hover:bg-black/[0.08]"}`}>
                      {on ? n + 1 : <span className="material-symbols-outlined text-[16px]">add</span>}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[13.5px] font-semibold truncate">{e.objective}</div>
                      <div className="text-[12px] text-[var(--color-outline)] mt-0.5 truncate">
                        {e.best_model ?? "-"} · <span className="tabular-nums text-[var(--color-on-surface-variant)] font-semibold">{fmt(e.holdout_score, 4)}</span> {e.metric} · {relativeTime(e.created_at)}
                      </div>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </Panel>
      )}

      {completed.length >= 2 && selected.length < 2 && (
        <div className="text-center text-[13px] text-[var(--color-outline)] py-6">Select {2 - selected.length} more run{selected.length === 1 ? "" : "s"} to compare.</div>
      )}
      {isFetching && selected.length >= 2 && !rows && <Skeleton className="h-[320px] !rounded-xl" />}

      {rows && selected.length >= 2 && Array.isArray(rows) && (
        <>
          {sameMetric && (
            <Panel className="p-7">
              <PanelHeader icon="bar_chart" title={`Holdout ${rows[0].baseline?.metric} vs naive baseline`} subtitle="The gap between the bars is what each model actually learned."
                right={<Legend items={[{ label: "Model", color: SERIES[0] }, { label: "Naive baseline", color: BASELINE_GRAY }]} />} />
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
            </Panel>
          )}

          <div className={`${panelClass} p-6 overflow-x-auto`}>
            <table className="w-full text-[13px] align-top">
              <thead>
                <tr>
                  <th className="text-left w-44 py-2" />
                  {rows.map((r, i) => (
                    <th key={r.experiment.id} className="text-left py-2 px-3">
                      <span className="inline-flex items-center gap-2 text-[14px] font-semibold">
                        <span className="w-6 h-6 rounded-md bg-[var(--color-primary)] text-white text-[11px] flex items-center justify-center">{i + 1}</span>{r.target ?? "clusters"}
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {fields.map((f) => (
                  <tr key={f.name} className="border-t border-black/[0.05] hover:bg-white/50">
                    <th className="text-left py-2.5 pr-3 text-[11px] uppercase tracking-wide text-[var(--color-outline)] font-bold align-top">{f.name}</th>
                    {rows.map((r) => <td key={r.experiment.id} className="py-2.5 px-3 align-top">{f.render(r)}</td>)}
                  </tr>
                ))}
                {metrics.map((m) => {
                  const b = best(m);
                  return (
                    <tr key={m} className="border-t border-black/[0.05] hover:bg-white/50">
                      <th className="text-left py-2.5 pr-3 text-[11px] uppercase tracking-wide text-[var(--color-outline)] font-bold">holdout {m}</th>
                      {rows.map((r) => {
                        const v = r.holdout[m];
                        const isBest = b !== null && v === b;
                        return (
                          <td key={r.experiment.id} className="py-2.5 px-3 font-mono">
                            {typeof v === "number" ? v.toFixed(4) : "-"}
                            {isBest && <span className="ml-2 inline-flex items-center gap-0.5 text-[10px] font-sans font-bold uppercase text-[#9a7a17] bg-[var(--color-primary)]/15 px-1.5 py-0.5 rounded-md"><span className="material-symbols-outlined icon-fill text-[11px]">star</span>best</span>}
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
