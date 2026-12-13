"use client";

import { API_BASE_URL } from "@/config";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AnimatePresence, motion } from "framer-motion";
import { CartesianGrid, Line, ResponsiveContainer, Scatter, ComposedChart, Tooltip, XAxis, YAxis } from "recharts";
import DecisionsPanel from "../results/DecisionsPanel";
import DriftPanel from "../results/DriftPanel";
import EvaluationPanel from "../results/EvaluationPanel";
import ModelLab from "../results/ModelLab";
import { AXIS_TICK, GRID, Legend, SERIES, TOOLTIP_STYLE, type Results, type Row } from "../results/shared";
import { CopyButton, Eyebrow, LinkButton, Panel, PanelHeader, duration, useEscape } from "../ui";

const MD = [
  "text-[14px] leading-[1.75] text-[var(--color-on-surface-variant)] [&>*+*]:mt-3",
  "[&_h1]:text-[18px] [&_h2]:text-[15.5px] [&_h3]:text-[14.5px] [&_h1]:font-semibold [&_h2]:font-semibold [&_h3]:font-semibold",
  "[&_h1]:text-[var(--color-on-background)] [&_h2]:text-[var(--color-on-background)] [&_h3]:text-[var(--color-on-background)]",
  "[&_h2]:mt-6 [&_h3]:mt-5 [&_h2]:pt-5 [&_h2]:border-t [&_h2]:border-black/[0.06] [&>:first-child]:mt-0",
  "[&_strong]:font-semibold [&_strong]:text-[var(--color-on-background)]",
  "[&_ul]:space-y-1.5 [&_li]:relative [&_li]:pl-5 [&_ul>li]:before:content-[''] [&_ul>li]:before:absolute [&_ul>li]:before:left-1 [&_ul>li]:before:top-[0.7em] [&_ul>li]:before:w-1.5 [&_ul>li]:before:h-1.5 [&_ul>li]:before:rounded-[2px] [&_ul>li]:before:bg-[var(--color-primary)]",
  "[&_code]:font-mono [&_code]:text-[12.5px] [&_code]:bg-[var(--color-primary)]/[0.12] [&_code]:text-[var(--color-on-background)] [&_code]:px-1.5 [&_code]:py-px [&_code]:rounded-md",
  "[&_table]:w-full [&_table]:text-[13px] [&_th]:text-left [&_th]:font-semibold [&_th]:text-[var(--color-on-background)] [&_th]:py-1.5 [&_th]:pr-3 [&_th]:border-b [&_th]:border-black/10 [&_td]:py-1.5 [&_td]:pr-3 [&_td]:border-b [&_td]:border-black/[0.05]",
].join(" ");

/** The model card is long and its tables duplicate the panels below: the overview shows only its prose sections. */
function proseSections(md: string): string {
  const parts = md.split(/\n(?=## )/);
  const head = parts[0].replace(/^# .*\n?/, "");
  const keep = parts.slice(1).filter((p) => !/\n\|/.test(p));
  return [head.trim(), ...keep].filter(Boolean).join("\n\n");
}

function ModelCardModal({ markdown, onClose }: { markdown: string; onClose: () => void }) {
  useEscape(onClose);
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}
      className="fixed inset-0 z-[100] flex items-center justify-center p-4 md:p-8 bg-[#121110]/45 backdrop-blur-md">
      <motion.div initial={{ scale: 0.96, y: 16 }} animate={{ scale: 1, y: 0 }} exit={{ scale: 0.96, y: 16 }} onClick={(e) => e.stopPropagation()}
        transition={{ type: "spring", stiffness: 320, damping: 30 }} className="bg-[#fdfcfa] rounded-xl shadow-2xl w-full max-w-4xl max-h-[88vh] flex flex-col overflow-hidden">
        <div className="flex items-center justify-between px-7 py-4 border-b border-black/[0.06]">
          <div className="flex items-center gap-3"><span className="material-symbols-outlined text-[var(--color-primary)]">description</span><span className="text-[15px] font-semibold">Model card</span></div>
          <div className="flex items-center gap-2">
            <CopyButton text={markdown} label="Copy markdown" />
            <button onClick={onClose} aria-label="Close" className="w-9 h-9 rounded-lg hover:bg-black/5 flex items-center justify-center"><span className="material-symbols-outlined">close</span></button>
          </div>
        </div>
        <div className={`overflow-y-auto custom-scrollbar px-8 py-7 ${MD}`}><ReactMarkdown remarkPlugins={[remarkGfm]}>{markdown}</ReactMarkdown></div>
      </motion.div>
    </motion.div>
  );
}

const lowerIsBetter = (m?: string) => m === "rmse" || m === "mae";
const f4 = (v?: number | null) => (v == null ? "-" : Number(v).toFixed(4));

const SECTIONS = [
  { id: "overview", label: "Overview", icon: "space_dashboard" },
  { id: "models", label: "Models", icon: "leaderboard" },
  { id: "evaluation", label: "Evaluation", icon: "monitoring" },
  { id: "lab", label: "Model lab", icon: "science" },
  { id: "monitor", label: "Monitor", icon: "query_stats" },
  { id: "export", label: "Ship it", icon: "rocket_launch" },
];

function SectionNav({ available }: { available: string[] }) {
  const [active, setActive] = useState("overview");
  useEffect(() => {
    const els = available.map((id) => document.getElementById(id)).filter(Boolean) as HTMLElement[];
    const io = new IntersectionObserver((entries) => {
      const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (vis[0]) setActive(vis[0].target.id);
    }, { rootMargin: "-120px 0px -55% 0px" });
    els.forEach((el) => io.observe(el));
    const atBottom = () => {
      const se = document.scrollingElement!;
      if (se.scrollHeight - se.scrollTop - se.clientHeight < 8) setActive(available[available.length - 1]);
    };
    window.addEventListener("scroll", atBottom, { passive: true });
    return () => { io.disconnect(); window.removeEventListener("scroll", atBottom); };
  }, [available]);
  return (
    <nav className="sticky top-0 z-30 -mx-1 px-1 py-2">
      <div className="inline-flex flex-wrap gap-1 p-1 rounded-lg bg-white/70 backdrop-blur-xl border border-white shadow-[0_10px_30px_-18px_rgba(0,0,0,0.35)]">
        {SECTIONS.filter((s) => available.includes(s.id)).map((s) => (
          <button key={s.id} onClick={() => document.getElementById(s.id)?.scrollIntoView({ behavior: "smooth", block: "start" })}
            className={`relative inline-flex items-center gap-1.5 h-8 px-3.5 rounded-md text-[12px] font-semibold transition-colors ${active === s.id ? "text-white" : "text-[var(--color-on-surface-variant)] hover:text-[var(--color-on-background)]"}`}>
            {active === s.id && <motion.span layoutId="section-pill" className="absolute inset-0 rounded-md bg-[var(--color-on-background)]" transition={{ type: "spring", stiffness: 400, damping: 34 }} />}
            <span className="material-symbols-outlined text-[15px] relative">{s.icon}</span>
            <span className="relative">{s.label}</span>
          </button>
        ))}
      </div>
    </nav>
  );
}

function Verdict({ r }: { r: Results }) {
  const e = r.experiment;
  const base = r.holdout?.baseline;
  const metric = base?.metric ?? e.metric;
  const lower = lowerIsBetter(metric);
  const lift = base ? (lower ? base.dummy - base.model : base.model - base.dummy) : null;
  const rel = base && base.dummy ? Math.abs(lift! / base.dummy) : null;
  const bounded = !lower && base && base.model <= 1 && base.dummy >= 0;
  const opts = r.config?.options;
  const ensembleWon = r.tuning?.ensembles?.some((x) => x.selected);

  return (
    <Panel className="overflow-hidden p-0">
      <div className="absolute -top-24 -right-24 w-[420px] h-[420px] rounded-full bg-[radial-gradient(circle,rgba(212,175,55,0.22),transparent_65%)] pointer-events-none" />
      <div className="relative grid lg:grid-cols-[1.25fr_1fr]">
        <div className="p-8 md:p-10">
          <div className="flex items-center gap-2 mb-4">
            <span className="inline-flex items-center gap-1.5 h-6 px-2.5 rounded-md bg-[#0aac23]/10 text-[#13692a] text-[11px] font-semibold">
              <span className="material-symbols-outlined icon-fill text-[14px]">verified</span>Model ready
            </span>
            <span className="text-[12px] text-[var(--color-outline)] font-medium capitalize">{e.task_type} · target <code className="text-[var(--color-on-background)]">{e.target_column}</code></span>
          </div>
          <Eyebrow>Selected model</Eyebrow>
          <h2 className="text-[clamp(1.6rem,2.6vw,2.3rem)] font-semibold tracking-[-0.025em] leading-tight mt-1 text-[var(--color-on-background)]">{e.best_model}</h2>
          <div className="mt-6 flex flex-wrap items-end gap-x-10 gap-y-4">
            <div>
              <Eyebrow>Holdout {metric}</Eyebrow>
              <div className="text-[56px] leading-none font-semibold tracking-[-0.04em] tabular-nums mt-2 bg-gradient-to-br from-[#1a1712] to-[#6b5414] bg-clip-text text-transparent">
                {f4(e.holdout_score)}
              </div>
            </div>
            {lift != null && (
              <div className="pb-1.5">
                <div className={`inline-flex items-center gap-1 text-[15px] font-semibold ${lift >= 0 ? "text-[#13692a]" : "text-[#9b2525]"}`}>
                  <span className="material-symbols-outlined text-[18px]">{lift >= 0 ? "trending_up" : "trending_down"}</span>
                  {lift >= 0 ? "+" : ""}{lift.toFixed(4)}{rel != null && isFinite(rel) ? ` (${(rel * 100).toFixed(0)}%)` : ""}
                </div>
                <div className="text-[12px] text-[var(--color-on-surface-variant)]">vs naive baseline ({f4(base?.dummy)})</div>
              </div>
            )}
          </div>
          {bounded && base && (
            <div className="mt-6 max-w-md">
              <div className="relative h-2 rounded-full bg-black/[0.06]">
                <motion.div initial={{ width: 0 }} animate={{ width: `${base.model * 100}%` }} transition={{ duration: 1, ease: [0.22, 1, 0.36, 1] }}
                  className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-[#e9cf7c] to-[#c99d22]" />
                <div className="absolute -top-1 w-[2px] h-4 bg-[var(--color-on-background)]/60 rounded" style={{ left: `${base.dummy * 100}%` }} />
              </div>
              <div className="flex justify-between text-[11px] text-[var(--color-outline)] mt-1.5 tabular-nums">
                <span>0</span><span style={{ marginLeft: `${base.dummy * 100 - 8}%` }} className="font-medium">baseline</span><span className="ml-auto">1</span>
              </div>
            </div>
          )}
        </div>
        <div className="relative p-8 md:p-10 lg:border-l border-t lg:border-t-0 border-black/[0.06] bg-white/40 grid grid-cols-2 gap-x-6 gap-y-6 content-center">
          {[
            { label: `CV ${e.metric}`, value: f4(e.score), sub: ensembleWon ? "ensemble beat best single" : "k-fold cross-validation" },
            { label: "Optuna", value: r.tuning?.n_trials ?? "-", sub: r.tuning?.n_trials ? `trials · ${r.tuning.improved ? "tuned params kept" : "defaults kept"}` : "tuning skipped" },
            { label: "Rows", value: (r.profile?.n_rows ?? e.n_rows)?.toLocaleString() ?? "-", sub: `${r.profile?.features.length ?? "?"} features used` },
            { label: "Wall time", value: duration(e.duration_s), sub: "end-to-end run" },
          ].map((s) => (
            <div key={s.label}>
              <Eyebrow>{s.label}</Eyebrow>
              <div className="text-[24px] font-semibold tabular-nums tracking-tight mt-1 truncate">{s.value}</div>
              <div className="text-[12px] text-[var(--color-on-surface-variant)]">{s.sub}</div>
            </div>
          ))}
          {opts && (
            <div className="col-span-2 flex flex-wrap gap-1.5 pt-1">
              {[
                { on: opts.feature_engineering, label: "Feature agent", icon: "auto_fix_high" },
                { on: opts.ensembles, label: "Ensembles", icon: "hub" },
                { on: true, label: `${opts.search[0].toUpperCase()}${opts.search.slice(1)} search`, icon: "tune" },
                ...(r.tuning?.class_weighted ? [{ on: true, label: "Class weights", icon: "balance" }] : []),
              ].map((c) => (
                <span key={c.label} className={`inline-flex items-center gap-1 h-6 px-2.5 rounded-md text-[11px] font-semibold border ${c.on ? "bg-white border-[var(--color-primary)]/40 text-[var(--color-on-background)]" : "border-black/10 text-[var(--color-outline)] line-through"}`}>
                  <span className={`material-symbols-outlined text-[13px] ${c.on ? "text-[var(--color-primary)]" : ""}`}>{c.icon}</span>{c.label}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </Panel>
  );
}

function DataChecks({ r }: { r: Results }) {
  const p = r.profile;
  if (!p) return null;
  const groups = [
    { label: "Numeric", n: p.numeric?.length ?? 0, icon: "numbers" },
    { label: "Dates", n: p.datetime?.length ?? 0, icon: "event" },
    { label: "Text", n: p.text?.length ?? 0, icon: "notes" },
    { label: "Categorical", n: p.features.length - (p.numeric?.length ?? 0) - (p.datetime?.length ?? 0) - (p.text?.length ?? 0), icon: "category" },
  ];
  const dropped = Object.entries(p.dropped ?? {});
  return (
    <Panel className="p-7 h-full">
      <PanelHeader icon="policy" tone="sage" title="Data checks" subtitle="What profiling found before any model was trained." />
      <div className="grid grid-cols-4 gap-2 mb-5">
        {groups.map((g) => (
          <div key={g.label} className="rounded-lg bg-white/70 border border-black/[0.05] p-3 text-center">
            <span className="material-symbols-outlined text-[18px] text-[var(--color-outline)]">{g.icon}</span>
            <div className="text-[20px] font-semibold tabular-nums">{g.n}</div>
            <div className="text-[11px] text-[var(--color-on-surface-variant)]">{g.label}</div>
          </div>
        ))}
      </div>
      <ul className="space-y-2 text-[13px]">
        {dropped.map(([col, why]) => (
          <li key={col} className="flex gap-2.5 items-start">
            <span className="material-symbols-outlined text-[17px] text-[#f18a59] mt-px">remove_circle</span>
            <span><span className="font-semibold">Dropped <code>{col}</code></span> <span className="text-[var(--color-on-surface-variant)]">{why}</span></span>
          </li>
        ))}
        {p.warnings.map((w) => (
          <li key={w} className="flex gap-2.5 items-start">
            <span className="material-symbols-outlined text-[17px] text-[#f18a59] mt-px">warning</span>
            <span className="text-[var(--color-on-surface-variant)]">{w}</span>
          </li>
        ))}
        {dropped.length === 0 && p.warnings.length === 0 && (
          <li className="flex gap-2.5 items-center text-[var(--color-on-surface-variant)]">
            <span className="material-symbols-outlined icon-fill text-[17px] text-[#0aac23]">check_circle</span>
            No leakage, ID columns or class-balance issues detected.
          </li>
        )}
      </ul>
    </Panel>
  );
}

function Leaderboard({ r }: { r: Results }) {
  const metric = r.experiment.metric;
  const lower = lowerIsBetter(metric);
  const rows = useMemo(() => {
    const singles = (r.leaderboard ?? []).filter((x) => x.status === "ok" && x.score != null)
      .map((x) => ({ name: x.model_name, score: x.score!, std: x.cv_std, secs: x.fit_seconds, kind: "single" as string }));
    const ens = (r.tuning?.ensembles ?? []).map((x) => ({ name: x.model_name, score: x.cv_mean, std: x.cv_std, secs: x.fit_seconds, kind: x.kind }));
    return [...singles, ...ens].sort((a, b) => (lower ? a.score - b.score : b.score - a.score));
  }, [r, lower]);
  const failed = (r.leaderboard ?? []).filter((x) => x.status !== "ok");
  const scores = rows.map((x) => x.score);
  const lo = Math.min(...scores), hi = Math.max(...scores);
  const w = (s: number) => (hi === lo ? 100 : 18 + 82 * (lower ? (hi - s) / (hi - lo) : (s - lo) / (hi - lo)));
  const selected = r.experiment.best_model;

  return (
    <Panel className="p-7">
      <PanelHeader icon="leaderboard" title="Model leaderboard"
        subtitle={<>Cross-validated {metric} before tuning, {lower ? "lower" : "higher"} is better. Ensembles are scored on the same folds. <span className="material-symbols-outlined icon-fill text-[14px] text-[var(--color-primary)] align-[-2px]">star</span> is the model being served.</>}
        right={<span className="text-[12px] text-[var(--color-outline)] font-medium">{rows.length} scored{failed.length ? ` · ${failed.length} skipped` : ""}</span>} />
      <div className="space-y-1">
        <div className="grid grid-cols-[28px_minmax(0,1.4fr)_minmax(0,2fr)_80px_64px] gap-3 px-3 pb-1 text-[11px] uppercase tracking-[0.1em] text-[var(--color-outline)] font-semibold">
          <span>#</span><span>Model</span><span>CV score</span><span className="text-right">± std</span><span className="text-right">Fit</span>
        </div>
        {rows.map((m, i) => {
          const isSel = m.name === selected || (selected?.startsWith(m.name));
          return (
            <motion.div key={m.name} initial={{ opacity: 0, y: 6 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.03 }}
              className={`grid grid-cols-[28px_minmax(0,1.4fr)_minmax(0,2fr)_80px_64px] gap-3 items-center px-3 py-2.5 rounded-lg transition-colors ${isSel ? "bg-[var(--color-primary)]/[0.09] ring-1 ring-[var(--color-primary)]/35" : "hover:bg-black/[0.025]"}`}>
              <span className={`text-[13px] font-bold tabular-nums ${i === 0 ? "text-[var(--color-primary)]" : "text-[var(--color-outline)]"}`}>{i + 1}</span>
              <span className="min-w-0 flex items-center gap-2">
                {isSel && <span title="Selected for serving" className="material-symbols-outlined icon-fill text-[16px] text-[var(--color-primary)] shrink-0">star</span>}
                <span className="text-[13.5px] font-semibold truncate" title={isSel ? `${m.name} (selected)` : m.name}>{m.name}</span>
                {m.kind !== "single" && <span className="shrink-0 text-[10px] uppercase tracking-wide font-bold px-1.5 py-0.5 rounded-md bg-[#257de0]/10 text-[#1b5fae]">{m.kind}</span>}

              </span>
              <span className="flex items-center gap-3 min-w-0">
                <span className="flex-1 h-2 rounded-lg bg-black/[0.05] overflow-hidden">
                  <motion.span className={`block h-full rounded-full ${isSel ? "bg-gradient-to-r from-[#e9cf7c] to-[#c99d22]" : "bg-[#257de0]/70"}`}
                    initial={{ width: 0 }} whileInView={{ width: `${w(m.score)}%` }} viewport={{ once: true }} transition={{ duration: 0.7, delay: i * 0.03 }} />
                </span>
                <span className="text-[13px] font-semibold tabular-nums w-[52px] text-right">{m.score.toFixed(4)}</span>
              </span>
              <span className="text-[12px] text-[var(--color-on-surface-variant)] tabular-nums text-right">{m.std != null ? m.std.toFixed(4) : "-"}</span>
              <span className="text-[12px] text-[var(--color-on-surface-variant)] tabular-nums text-right">{m.secs != null ? `${m.secs.toFixed(1)}s` : "-"}</span>
            </motion.div>
          );
        })}
        {failed.map((m) => (
          <div key={m.model_name} className="grid grid-cols-[28px_1fr_auto] gap-3 px-3 py-2 text-[12px] text-[var(--color-outline)]" title={m.error}>
            <span>–</span><span className="line-through">{m.model_name}</span><span className="uppercase tracking-wide">{m.status}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}

function TuningChart({ r }: { r: Results }) {
  const t = r.tuning;
  const lower = lowerIsBetter(t?.metric);
  const data = useMemo(() => {
    const h = t?.history ?? [];
    return h.map((s, i) => {
      const seen = h.slice(0, i + 1);
      return { trial: i + 1, score: s, best: lower ? Math.min(...seen) : Math.max(...seen) };
    });
  }, [t, lower]);
  if (!t || data.length < 2) return null;
  const params = Object.entries(t.best_parameters ?? {});
  return (
    <Panel className="p-7">
      <PanelHeader icon="tune" title={`Tuning ${t.model_name}`}
        subtitle={<>{t.search_method ?? "Optuna"}: {t.n_trials} trials, {t.n_pruned ?? 0} pruned. Untuned CV {f4(t.baseline_cv_score)} → tuned {f4(t.single_model_cv_score ?? t.cv_score)}.</>}
        right={<Legend items={[{ label: "Trial score", color: SERIES[0] }, { label: "Best so far", color: SERIES[1] }]} />} />
      <div className="grid lg:grid-cols-[1fr_260px] gap-6">
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="trial" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: GRID }} label={{ value: "trial", position: "insideBottomRight", offset: -2, fill: "var(--color-outline)", fontSize: 11 }} />
            <YAxis tick={AXIS_TICK} tickLine={false} axisLine={false} domain={["auto", "auto"]} width={52} tickFormatter={(v) => Number(v).toFixed(3)} />
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v, n) => [Number(v).toFixed(4), n === "best" ? "Best so far" : "Trial score"]} labelFormatter={(l) => `Trial ${l}`} />
            <Line type="stepAfter" dataKey="best" stroke={SERIES[1]} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Scatter dataKey="score" fill={SERIES[0]} stroke="#fff" strokeWidth={2} r={5} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
        {params.length > 0 && (
          <div className="rounded-lg bg-white/70 border border-black/[0.05] p-4">
            <Eyebrow className="mb-2">Best parameters</Eyebrow>
            <dl className="space-y-1.5">
              {params.map(([k, v]) => (
                <div key={k} className="flex justify-between gap-3 text-[12.5px]">
                  <dt className="text-[var(--color-on-surface-variant)] truncate font-mono">{k}</dt>
                  <dd className="font-semibold tabular-nums font-mono">{typeof v === "number" ? (Number.isInteger(v) ? v : v.toPrecision(3)) : String(v)}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}
      </div>
    </Panel>
  );
}

function Drivers({ r }: { r: Results }) {
  const feats = (r.explainability?.features ?? []).filter((f) => f.importance > 0).slice(0, 10);
  if (!feats.length) return null;
  const top = feats[0].importance;
  return (
    <Panel className="p-7 h-full">
      <PanelHeader icon="waterfall_chart" title="Key drivers"
        subtitle="Permutation importance on the holdout: how much the score drops when a column is shuffled." />
      <div className="space-y-2.5">
        {feats.map((f, i) => (
          <div key={f.feature} className="group" title={`${f.importance.toFixed(4)} ± ${f.std.toFixed(4)}`}>
            <div className="flex justify-between text-[12.5px] mb-1">
              <span className="font-semibold truncate pr-2">{f.feature}</span>
              <span className="tabular-nums text-[var(--color-on-surface-variant)]">{f.importance.toFixed(4)}</span>
            </div>
            <div className="relative h-2 rounded-full bg-black/[0.05]">
              <motion.div className="absolute inset-y-0 left-0 rounded-full bg-[#257de0] group-hover:bg-[#1b5fae] transition-colors"
                initial={{ width: 0 }} whileInView={{ width: `${(f.importance / top) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.6, delay: i * 0.04 }} />
              <div className="absolute top-1/2 -translate-y-1/2 h-[2px] bg-[var(--color-on-background)]/35"
                style={{ left: `${Math.max(0, (f.importance - f.std) / top) * 100}%`, width: `${(Math.min(1, (f.importance + f.std) / top) - Math.max(0, (f.importance - f.std) / top)) * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
      <div className="text-[11px] text-[var(--color-outline)] mt-4 flex items-center gap-2"><span className="inline-block w-4 h-[2px] bg-[var(--color-on-background)]/35" />± one standard deviation across shuffles</div>
    </Panel>
  );
}

function ShipIt({ r, sessionId, onPreview }: { r: Results; sessionId: string; onPreview: () => void }) {
  const curl = `curl -X POST ${API_BASE_URL}/api/v1/predict/${sessionId} \\\n  -H "Content-Type: application/json" \\\n  -d '{"rows": [{ ... }]}'`;
  const items = [
    { href: `${API_BASE_URL}/api/v1/export/${sessionId}`, icon: "deployed_code", title: "Deployable package", body: "FastAPI server, CLI, Dockerfile and pinned requirements. Runs anywhere Python does.", primary: true },
    { href: `${API_BASE_URL}/api/v1/download/artifacts/${sessionId}`, icon: "description", title: "Model card & reports", body: "Markdown model card, leaderboard, tuning, holdout and drift reference." },
    { href: `${API_BASE_URL}/api/v1/download/model/${sessionId}`, icon: "inventory_2", title: "model.joblib", body: "The fitted scikit-learn pipeline, preprocessing included." },
  ];
  return (
    <Panel id="export" className="p-7 scroll-mt-20">
      <PanelHeader icon="rocket_launch" tone="ink" title="Ship it" subtitle={`${r.experiment.best_model} is already being served by this API. Take it with you, or call it from here.`}
        right={<button onClick={onPreview} className="text-[12px] font-semibold text-[var(--color-on-surface-variant)] hover:text-[var(--color-on-background)] inline-flex items-center gap-1"><span className="material-symbols-outlined text-[16px]">table_view</span>Preview training data</button>} />
      <div className="grid md:grid-cols-3 gap-3">
        {items.map((it) => (
          <a key={it.title} href={it.href} download
            className={`group relative rounded-xl p-5 border transition-all duration-300 hover:-translate-y-0.5 ${it.primary ? "bg-[var(--color-on-background)] text-white border-transparent shadow-[0_20px_40px_-20px_rgba(0,0,0,0.7)]" : "bg-white/70 border-black/[0.06] hover:bg-white hover:shadow-[0_16px_32px_-20px_rgba(0,0,0,0.35)]"}`}>
            <div className="flex items-start justify-between">
              <span className={`material-symbols-outlined text-[26px] ${it.primary ? "text-[#e9cf7c]" : "text-[var(--color-primary)]"}`}>{it.icon}</span>
              <span className={`material-symbols-outlined text-[20px] transition-transform group-hover:translate-y-0.5 ${it.primary ? "text-white/60" : "text-[var(--color-outline)]"}`}>download</span>
            </div>
            <div className="text-[15px] font-semibold mt-4">{it.title}</div>
            <div className={`text-[12.5px] mt-1 leading-snug ${it.primary ? "text-white/65" : "text-[var(--color-on-surface-variant)]"}`}>{it.body}</div>
          </a>
        ))}
      </div>
      <div className="mt-4 rounded-xl bg-[#15151a] text-white/85 p-4 flex items-start justify-between gap-4">
        <pre className="text-[12px] font-mono leading-relaxed overflow-x-auto custom-scrollbar"><span className="text-[#e9cf7c]">$</span> {curl}</pre>
        <div className="shrink-0 flex gap-2">
          <CopyButton text={curl} />
          <LinkButton href={`${API_BASE_URL}/docs`} external size="sm" icon="open_in_new">API docs</LinkButton>
        </div>
      </div>
    </Panel>
  );
}

export default function ResultsView({ sessionId, onPreview }: { sessionId: string; onPreview: () => void }) {
  const queryClient = useQueryClient();
  const { data: r } = useQuery<Results | null>({
    queryKey: ["results", sessionId],
    queryFn: async () => { const res = await fetch(`${API_BASE_URL}/api/v1/results/${sessionId}`); return res.ok ? res.json() : null; },
  });
  const [cardOpen, setCardOpen] = useState(false);
  const { data: recommendation } = useQuery<string | null>({
    queryKey: ["recommendation", sessionId],
    queryFn: async () => { const res = await fetch(`${API_BASE_URL}/api/v1/recommendation/${sessionId}`); return res.ok ? (await res.json()).markdown : null; },
  });
  const { data: labRow } = useQuery<Row | null>({
    queryKey: ["lab-row", sessionId, r?.profile?.target],
    enabled: !!r?.profile,
    queryFn: async () => {
      const res = await fetch(`${API_BASE_URL}/api/v1/dataset/preview/${sessionId}?rows=1`);
      if (!res.ok) return null;
      const d = await res.json();
      if (!d?.rows?.length) return null;
      const row = { ...d.rows[0] };
      if (r?.profile?.target) delete row[r.profile.target];
      return row;
    },
  });

  if (!r) {
    return (
      <div className="grid gap-4">
        {[220, 320, 280].map((h) => <div key={h} className="animate-pulse rounded-xl bg-white/50" style={{ height: h }} />)}
      </div>
    );
  }

  const supervised = r.experiment.task_type !== "clustering";
  const hasLab = !!(labRow && r.schema && supervised);
  const available = ["overview", "models", ...(r.evaluation ? ["evaluation"] : []), ...(hasLab ? ["lab"] : []), ...(r.schema ? ["monitor"] : []), "export"];

  return (
    <motion.div initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, type: "spring", damping: 24 }} className="flex flex-col gap-5 pb-16">
      <SectionNav available={available} />

      <div id="overview" className="flex flex-col gap-5 scroll-mt-20">
        <Verdict r={r} />
        <div className="grid xl:grid-cols-[1.6fr_1fr] gap-5">
          {recommendation ? (
            <Panel className="p-8 overflow-hidden">
              <div className="absolute top-0 right-0 w-[380px] h-[380px] bg-[radial-gradient(circle,rgba(125,140,131,0.14),transparent_65%)] pointer-events-none" />
              <PanelHeader icon="psychology" title="Architect's summary" subtitle="Written from the run's own reports: what was built, how well it works, and what to watch."
                right={<button onClick={() => setCardOpen(true)} className="inline-flex items-center gap-1 h-8 px-3.5 rounded-lg text-[12px] font-semibold bg-white/80 border border-black/[0.08] hover:bg-white"><span className="material-symbols-outlined text-[16px]">article</span>Full model card</button>} />
              <div className={`relative ${MD}`}>
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{proseSections(recommendation)}</ReactMarkdown>
              </div>
            </Panel>
          ) : <div className="animate-pulse rounded-xl bg-white/50 min-h-[240px]" />}
          <DataChecks r={r} />
        </div>
      </div>

      <div id="models" className="flex flex-col gap-5 scroll-mt-20">
        <div className="grid xl:grid-cols-[1.6fr_1fr] gap-5 items-start">
          <Leaderboard r={r} />
          <Drivers r={r} />
        </div>
        <TuningChart r={r} />
        <DecisionsPanel results={r} />
      </div>

      {r.evaluation && (
        <div id="evaluation" className="scroll-mt-20">
          <EvaluationPanel sessionId={sessionId} results={r} onChanged={() => queryClient.invalidateQueries({ queryKey: ["results", sessionId] })} />
        </div>
      )}
      {hasLab && (
        <div id="lab" className="scroll-mt-20">
          <ModelLab key={sessionId} sessionId={sessionId} schema={r.schema!} taskType={r.experiment.task_type} initialRow={labRow!} />
        </div>
      )}
      {r.schema && <div id="monitor" className="scroll-mt-20"><DriftPanel sessionId={sessionId} /></div>}
      <ShipIt r={r} sessionId={sessionId} onPreview={onPreview} />
      <AnimatePresence>{cardOpen && recommendation && <ModelCardModal markdown={recommendation} onClose={() => setCardOpen(false)} />}</AnimatePresence>
    </motion.div>
  );
}


