"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { AXIS_TICK, Card, DOWN, GRID, Legend, SERIES, TOOLTIP_STYLE, UP, type Row, type SchemaEntry } from "./shared";

interface Explanation {
  output: string; base_value: number; prediction_value: number; prediction: string | number;
  probabilities: Record<string, number> | null; narrative?: string; narrative_source?: string;
  contributions: { feature: string; value: string | number | null; contribution: number }[];
}
interface WhatIf { feature: string; kind: string; output: string; current: { value: unknown; output: number }; points: { value: string | number; output: number }[] }

function useDebounced<T>(value: T, ms = 350): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${API_BASE_URL}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? r.statusText);
  return r.json();
}

const short = (v: unknown) => {
  if (v === null || v === undefined || v === "") return "missing";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(2);
  const s = String(v);
  return s.length > 18 ? `${s.slice(0, 16)}…` : s;
};

export default function ModelLab({ sessionId, schema, taskType, initialRow }: {
  sessionId: string; schema: Record<string, SchemaEntry>; taskType: string; initialRow: Row;
}) {
  const [row, setRow] = useState<Row>(initialRow);
  const [feature, setFeature] = useState<string | null>(null);
  const debounced = useDebounced(row);
  const isProb = taskType === "classification";
  const show = (v: number) => (isProb ? `${(v * 100).toFixed(1)}%` : v.toLocaleString(undefined, { maximumSignificantDigits: 4 }));

  const original = useQuery<Explanation>({
    queryKey: ["explain", sessionId, JSON.stringify(initialRow)],
    queryFn: () => post(`/api/v1/explain/${sessionId}`, { row: initialRow, narrative: false }),
    staleTime: Infinity,
  });
  const current = useQuery<Explanation>({
    queryKey: ["explain", sessionId, JSON.stringify(debounced), "narrative"],
    queryFn: () => post(`/api/v1/explain/${sessionId}`, { row: debounced, narrative: true }),
    placeholderData: (prev) => prev,
  });
  const exp = current.data;
  const sweepable = Object.entries(schema).filter(([, s]) => s.kind === "numeric" || s.kind === "categorical").map(([k]) => k);
  const topFeature = exp?.contributions.find((c) => sweepable.includes(c.feature))?.feature ?? sweepable[0];
  const activeFeature = feature ?? topFeature;
  const whatIf = useQuery<WhatIf>({
    queryKey: ["whatif", sessionId, JSON.stringify(debounced), activeFeature],
    queryFn: () => post(`/api/v1/whatif/${sessionId}`, { row: debounced, feature: activeFeature }),
    enabled: !!activeFeature,
    placeholderData: (prev) => prev,
  });

  const bars = useMemo(() => (exp?.contributions ?? []).slice(0, 10).map((c) => ({
    name: `${c.feature} = ${short(c.value)}`, value: isProb ? c.contribution * 100 : c.contribution,
  })), [exp, isProb]);

  const delta = exp && original.data ? exp.prediction_value - original.data.prediction_value : 0;
  const changed = JSON.stringify(row) !== JSON.stringify(initialRow);

  const setField = (k: string, raw: string) => {
    const s = schema[k];
    const v = raw === "" ? null : s?.kind === "numeric" ? Number(raw) : raw;
    setRow((r) => ({ ...r, [k]: v }));
  };

  return (
    <Card icon="science" title="Try the model: explain & what-if"
      subtitle="Edit any field: the prediction, its Shapley explanation and the what-if curve update live."
      right={changed ? <button onClick={() => setRow(initialRow)} className="text-[13px] font-bold px-4 py-2 rounded-full bg-white border border-[var(--color-outline-variant)]">Reset row</button> : null}>
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-8">
        {/* Inputs */}
        <div className="xl:col-span-3 grid grid-cols-2 xl:grid-cols-1 gap-3 max-h-[640px] overflow-y-auto pr-2 custom-scrollbar">
          {Object.entries(schema).map(([k, s]) => {
            const v = row[k];
            const edited = JSON.stringify(v) !== JSON.stringify(initialRow[k]);
            return (
              <label key={k} className="flex flex-col gap-1">
                <span className={`text-[12px] font-bold ${edited ? "text-[var(--color-primary)]" : "text-[var(--color-on-surface-variant)]"}`}>
                  {k}{edited && " •"}
                </span>
                {s.kind === "categorical" ? (
                  <select value={v === null || v === undefined ? "" : String(v)} onChange={(e) => setField(k, e.target.value)}
                    className="px-3 py-2 rounded-xl bg-white border border-[var(--color-outline-variant)]/50 text-[13px]">
                    <option value="">(missing)</option>
                    {[...new Set([...(s.levels ?? []), ...(v !== null && v !== undefined ? [String(v)] : [])])].map((l) => <option key={l} value={l}>{l}</option>)}
                  </select>
                ) : (
                  <input type={s.kind === "numeric" ? "number" : "text"} value={v === null || v === undefined ? "" : String(v)}
                    step={s.integer ? 1 : "any"} placeholder={s.kind === "numeric" ? `median ${s.median}` : s.example}
                    onChange={(e) => setField(k, e.target.value)}
                    className="px-3 py-2 rounded-xl bg-white border border-[var(--color-outline-variant)]/50 text-[13px]" />
                )}
              </label>
            );
          })}
        </div>

        {/* Prediction + explanation */}
        <div className="xl:col-span-5 flex flex-col gap-4">
          <div className="bg-white/70 rounded-2xl p-5 border border-[var(--color-outline-variant)]/30">
            <div className="text-[11px] uppercase tracking-wide font-bold text-[var(--color-outline)]">Prediction</div>
            {exp ? (
              <>
                <div className="flex items-baseline gap-3 mt-1">
                  <span className="text-[28px] font-semibold text-[var(--color-on-background)]">{String(exp.prediction)}</span>
                  <span className="text-[14px] font-semibold text-[var(--color-outline)]">{exp.output} = {show(exp.prediction_value)}</span>
                </div>
                {changed && original.data && (
                  <div className="text-[13px] font-semibold mt-1" style={{ color: Math.abs(delta) < 1e-9 ? "var(--color-outline)" : "var(--color-on-background)" }}>
                    <span className="material-symbols-outlined text-[16px] align-middle mr-1" style={{ color: delta > 0 ? UP : DOWN }}>
                      {delta > 0 ? "trending_up" : delta < 0 ? "trending_down" : "trending_flat"}
                    </span>
                    was {show(original.data.prediction_value)} for the original row ({delta >= 0 ? "+" : "−"}{isProb ? `${Math.abs(delta * 100).toFixed(1)} pts` : Math.abs(delta).toPrecision(3)})
                  </div>
                )}
              </>
            ) : current.isError ? (
              <div className="text-[13px] text-[var(--color-error)] font-semibold mt-1">{String(current.error)}</div>
            ) : <div className="text-[13px] text-[var(--color-outline)] mt-1">Scoring…</div>}
          </div>

          {exp && (
            <div>
              <div className="flex items-center justify-between mb-1">
                <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide">Why: Shapley contributions{isProb ? " (points)" : ""}</div>
                <Legend items={[{ label: "pushes up", color: UP }, { label: "pulls down", color: DOWN }]} />
              </div>
              <ResponsiveContainer width="100%" height={Math.max(160, bars.length * 30)}>
                <BarChart data={bars} layout="vertical" margin={{ top: 0, right: 20, left: 10, bottom: 0 }}>
                  <CartesianGrid stroke={GRID} horizontal={false} />
                  <XAxis type="number" tick={AXIS_TICK} />
                  <YAxis type="category" dataKey="name" width={170} tick={{ ...AXIS_TICK, fill: "var(--color-on-surface)" }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(0,0,0,0.03)" }}
                    formatter={(v) => [`${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(isProb ? 1 : 3)}${isProb ? " pts" : ""}`, "contribution"]} />
                  <ReferenceLine x={0} stroke="var(--color-outline)" />
                  <Bar dataKey="value" barSize={16} radius={4} isAnimationActive={false}>
                    {bars.map((b) => <Cell key={b.name} fill={b.value >= 0 ? UP : DOWN} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-[11px] text-[var(--color-outline)] font-semibold">
                Starts from the average {exp.output} ({show(exp.base_value)}); the bars add up to this row&apos;s value ({show(exp.prediction_value)}).
              </p>
              {exp.narrative && (
                <div className="mt-3 p-4 rounded-2xl bg-[var(--color-surface-container)] text-[13px] leading-relaxed font-medium text-[var(--color-on-surface-variant)]">
                  <span className="material-symbols-outlined text-[16px] align-middle mr-1 text-[var(--color-primary)]">
                    {exp.narrative_source === "llm" ? "auto_awesome" : "notes"}
                  </span>
                  {exp.narrative}
                </div>
              )}
            </div>
          )}
        </div>

        {/* What-if */}
        <div className="xl:col-span-4 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide">What if…</div>
            <select value={activeFeature ?? ""} onChange={(e) => setFeature(e.target.value)}
              className="px-3 py-1.5 rounded-xl bg-white border border-[var(--color-outline-variant)]/50 text-[13px] font-semibold">
              {sweepable.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </div>
          {whatIf.data && (
            <>
              <ResponsiveContainer width="100%" height={260}>
                {whatIf.data.kind === "numeric" ? (
                  <LineChart data={whatIf.data.points} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                    <CartesianGrid stroke={GRID} vertical={false} />
                    <XAxis dataKey="value" type="number" domain={["dataMin", "dataMax"]} tick={AXIS_TICK} tickFormatter={(v) => Number(v).toPrecision(3)} />
                    <YAxis tick={AXIS_TICK} tickFormatter={(v) => (isProb ? `${Math.round(v * 100)}%` : Number(v).toPrecision(3))} domain={["auto", "auto"]} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [show(Number(v)), whatIf.data!.output]}
                      labelFormatter={(l) => `${whatIf.data!.feature} = ${Number(l).toPrecision(4)}`} />
                    {typeof whatIf.data.current.value === "number" && (
                      <ReferenceLine x={whatIf.data.current.value} stroke="var(--color-on-background)" strokeDasharray="4 3"
                        label={{ value: "this row", position: "top", fill: "var(--color-outline)", fontSize: 11 }} />
                    )}
                    <Line dataKey="output" stroke={SERIES[0]} strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} isAnimationActive={false} />
                  </LineChart>
                ) : (
                  <BarChart data={whatIf.data.points} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                    <CartesianGrid stroke={GRID} vertical={false} />
                    <XAxis dataKey="value" tick={AXIS_TICK} interval={0} tickFormatter={(v) => short(v)} />
                    <YAxis tick={AXIS_TICK} tickFormatter={(v) => (isProb ? `${Math.round(v * 100)}%` : Number(v).toPrecision(3))} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(0,0,0,0.03)" }} formatter={(v) => [show(Number(v)), whatIf.data!.output]} />
                    <Bar dataKey="output" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      {whatIf.data.points.map((p) => (
                        <Cell key={String(p.value)} fill={String(p.value) === String(whatIf.data!.current.value) ? SERIES[1] : SERIES[0]} />
                      ))}
                    </Bar>
                  </BarChart>
                )}
              </ResponsiveContainer>
              <p className="text-[12px] text-[var(--color-outline)] font-medium">
                {whatIf.data.output} as <b>{whatIf.data.feature}</b> varies over its training range, with every other field held at this row&apos;s values
                {whatIf.data.kind === "categorical" && <> (this row&apos;s value in orange)</>}.
                {" "}Range: {show(Math.min(...whatIf.data.points.map((p) => p.output)))} to {show(Math.max(...whatIf.data.points.map((p) => p.output)))}.
              </p>
            </>
          )}
        </div>
      </div>
    </Card>
  );
}
