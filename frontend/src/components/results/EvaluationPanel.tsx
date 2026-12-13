"use client";

import { API_BASE_URL } from "@/config";
import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis,
} from "recharts";
import { AXIS_TICK, Card, GRID, Legend, SERIES, TOOLTIP_STYLE, fmt, pct, type Results, type SweepPoint } from "./shared";

function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(1, ...matrix.flat());
  return (
    <div>
      <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide mb-2">Confusion matrix (holdout)</div>
      <table className="text-[12px] font-semibold border-separate" style={{ borderSpacing: 2 }}>
        <thead>
          <tr>
            <th className="text-left pr-2 text-[var(--color-outline)] font-semibold">actual ↓ / predicted →</th>
            {labels.map((l) => <th key={l} className="px-2 text-[var(--color-on-background)]">{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th className="text-left pr-2 text-[var(--color-on-background)]">{labels[i]}</th>
              {row.map((v, j) => {
                const a = v / max;
                return (
                  <td key={j} title={`actual ${labels[i]}, predicted ${labels[j]}: ${v}`}
                    className="w-16 h-11 text-center rounded-md"
                    style={{ background: `rgba(37,125,224,${0.08 + 0.85 * a})`, color: a > 0.55 ? "#fff" : "var(--color-on-background)" }}>
                    {v}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ThresholdExplorer({ sessionId, sweep, tuned, active, positive, onChanged }: {
  sessionId: string; sweep: SweepPoint[]; tuned: number | null; active: number | null; positive: string; onChanged: () => void;
}) {
  const start = active ?? tuned ?? 0.5;
  const [t, setT] = useState(start);
  const [saving, setSaving] = useState(false);
  const point = sweep.reduce((best, p) => (Math.abs(p.threshold - t) < Math.abs(best.threshold - t) ? p : best), sweep[0]);

  const save = async (value: number | null) => {
    setSaving(true);
    try {
      await fetch(`${API_BASE_URL}/api/v1/threshold/${sessionId}`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ threshold: value }),
      });
      if (value === null && tuned !== null) setT(tuned);
      onChanged();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide">Decision threshold</div>
        <Legend items={[{ label: "Precision", color: SERIES[0] }, { label: "Recall", color: SERIES[1] }, { label: "F1", color: SERIES[2] }]} />
      </div>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={sweep} margin={{ top: 5, right: 10, left: -20, bottom: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="threshold" type="number" domain={[0, 1]} tick={AXIS_TICK} tickCount={6} />
          <YAxis domain={[0, 1]} tick={AXIS_TICK} tickCount={5} />
          <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => fmt(Number(v))} labelFormatter={(l) => `threshold ${l}`} />
          <ReferenceLine x={t} stroke="var(--color-on-background)" strokeDasharray="4 3" />
          {tuned !== null && <ReferenceLine x={tuned} stroke="var(--color-outline)" strokeDasharray="2 4"
            label={{ value: "tuned", position: "top", fill: "var(--color-outline)", fontSize: 11 }} />}
          <Line dataKey="precision" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="recall" stroke={SERIES[1]} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="f1" stroke={SERIES[2]} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <input type="range" min={0.02} max={0.98} step={0.02} value={t} onChange={(e) => setT(Number(e.target.value))}
        aria-label="Decision threshold" className="w-full accent-[var(--color-primary)]" />
      <div className="grid grid-cols-4 gap-2 text-center">
        {[["Threshold", t.toFixed(2)], ["Precision", pct(point.precision)], ["Recall", pct(point.recall)],
          [`Flagged '${positive}'`, pct(point.positive_rate)]].map(([k, v]) => (
          <div key={k} className="bg-white/70 rounded-xl py-2 border border-[var(--color-outline-variant)]/30">
            <div className="text-[10px] uppercase tracking-wide font-bold text-[var(--color-outline)]">{k}</div>
            <div className="text-[16px] font-semibold text-[var(--color-on-background)]">{v}</div>
          </div>
        ))}
      </div>
      <p className="text-[12px] text-[var(--color-outline)] font-medium">
        Of rows flagged at this threshold, {pct(point.precision, 0)} really are &apos;{positive}&apos;; it catches {pct(point.recall, 0)} of all
        &apos;{positive}&apos; cases. Serving now uses <b>{(active ?? tuned ?? 0.5).toFixed(2)}</b>
        {tuned !== null && <> (tuned on out-of-fold predictions: {tuned.toFixed(2)})</>}.
      </p>
      <div className="flex gap-2">
        <button disabled={saving} onClick={() => save(Number(t.toFixed(2)))}
          className="bg-black text-white px-4 py-2 rounded-full text-[13px] font-bold disabled:opacity-50">Use {t.toFixed(2)} for predictions</button>
        <button disabled={saving} onClick={() => save(null)}
          className="bg-white border border-[var(--color-outline-variant)] px-4 py-2 rounded-full text-[13px] font-bold disabled:opacity-50">Reset to tuned</button>
      </div>
    </div>
  );
}

export default function EvaluationPanel({ sessionId, results, onChanged }: { sessionId: string; results: Results; onChanged: () => void }) {
  const ev = results.evaluation;
  const cm = results.holdout?.confusion_matrix;
  if (!ev) return null;

  if (ev.kind === "regression" && ev.scatter) {
    const vals = ev.scatter.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    return (
      <Card icon="scatter_plot" title="Model quality on the holdout" subtitle="Each dot is an unseen row. On the dashed line, prediction = actual.">
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-8">
          <div>
            <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide mb-2">Predicted vs actual</div>
            <ResponsiveContainer width="100%" height={280}>
              <ScatterChart margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                <CartesianGrid stroke={GRID} />
                <XAxis dataKey="actual" type="number" name="actual" domain={[lo, hi]} tick={AXIS_TICK} tickFormatter={(v) => Number(v).toPrecision(3)} />
                <YAxis dataKey="predicted" type="number" name="predicted" domain={[lo, hi]} tick={AXIS_TICK} tickFormatter={(v) => Number(v).toPrecision(3)} />
                <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => fmt(Number(v))} />
                <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="var(--color-outline)" strokeDasharray="4 4" />
                <Scatter data={ev.scatter} fill={SERIES[0]} fillOpacity={0.55} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div>
            <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide mb-2">Residuals (actual − predicted)</div>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={ev.residual_hist} margin={{ top: 5, right: 10, left: -10, bottom: 5 }} barCategoryGap={2}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="bin" tick={AXIS_TICK} tickFormatter={(v) => Number(v).toPrecision(2)} />
                <YAxis tick={AXIS_TICK} allowDecimals={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} labelFormatter={(l) => `residual ≈ ${l}`} />
                <ReferenceLine x={ev.residual_hist?.reduce((a, b) => (Math.abs(b.bin) < Math.abs(a.bin) ? b : a)).bin}
                  stroke="var(--color-outline)" strokeDasharray="4 4" />
                <Bar dataKey="count" fill={SERIES[0]} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>
    );
  }

  const binary = !!ev.roc;
  return (
    <Card icon="monitoring" title="Model quality on the holdout"
      subtitle={binary
        ? `ROC-AUC ${fmt(ev.roc_auc)} · average precision ${fmt(ev.average_precision)} (a random model scores ${fmt(ev.prevalence)}) · positive class '${ev.positive_class}'`
        : "Rows are the true class, columns the prediction."}>
      <div className={`grid grid-cols-1 ${binary ? "xl:grid-cols-3" : ""} gap-8`}>
        {binary && (
          <>
            <div>
              <div className="flex items-center justify-between mb-2">
                <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide">ROC curve</div>
                <Legend items={[{ label: "Model", color: SERIES[0] }, { label: "Random", color: "#9a9a9a", dashed: true }]} />
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={ev.roc} margin={{ top: 5, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={AXIS_TICK} tickCount={6} />
                  <YAxis dataKey="tpr" domain={[0, 1]} tick={AXIS_TICK} tickCount={6} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => fmt(Number(v))} labelFormatter={(l) => `false positive rate ${fmt(Number(l))}`} />
                  <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#9a9a9a" strokeDasharray="4 4" />
                  <Line dataKey="tpr" name="true positive rate" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
              <div className="text-[11px] text-[var(--color-outline)] font-semibold text-center">false positive rate → (y: true positive rate)</div>
            </div>
            <div>
              <div className="flex items-center justify-between mb-2">
                <div className="text-[12px] font-bold text-[var(--color-outline)] uppercase tracking-wide">Precision-recall</div>
                <Legend items={[{ label: "Model", color: SERIES[0] }, { label: "Random", color: "#9a9a9a", dashed: true }]} />
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={ev.pr} margin={{ top: 5, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid stroke={GRID} />
                  <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={AXIS_TICK} tickCount={6} />
                  <YAxis domain={[0, 1]} tick={AXIS_TICK} tickCount={6} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => fmt(Number(v))} labelFormatter={(l) => `recall ${fmt(Number(l))}`} />
                  <ReferenceLine y={ev.prevalence ?? 0} stroke="#9a9a9a" strokeDasharray="4 4" />
                  <Line dataKey="precision" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
              <div className="text-[11px] text-[var(--color-outline)] font-semibold text-center">recall → (y: precision)</div>
            </div>
            {ev.threshold_sweep && (
              <ThresholdExplorer sessionId={sessionId} sweep={ev.threshold_sweep} tuned={results.serving?.tuned_threshold ?? null}
                active={results.serving?.threshold ?? null} positive={ev.positive_class ?? "1"} onChanged={onChanged} />
            )}
          </>
        )}
        {cm?.labels && cm.matrix.length > 0 && <ConfusionMatrix labels={cm.labels} matrix={cm.matrix} />}
      </div>
    </Card>
  );
}
