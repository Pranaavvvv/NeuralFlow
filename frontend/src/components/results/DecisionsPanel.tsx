"use client";

import { Card, fmt, type Results } from "./shared";

const STATUS_STYLE: Record<string, { icon: string; label: string; color: string }> = {
  kept: { icon: "check_circle", label: "Kept", color: "#0aac23" },
  rejected: { icon: "remove_circle", label: "Rejected", color: "#8f8a81" },
  invalid: { icon: "block", label: "Blocked", color: "#dc3c3d" },
};

export default function DecisionsPanel({ results }: { results: Results }) {
  const fe = results.feature_engineering;
  const tuning = results.tuning;
  const lift = fe?.enabled && fe.final_score !== undefined && fe.baseline_score !== undefined ? fe.final_score - fe.baseline_score : null;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
      {fe?.enabled && (
        <div className="xl:col-span-2">
          <Card icon="auto_fix_high" title="Feature engineering agent"
            subtitle={<>
              {fe.source === "llm" ? "The LLM proposed" : "The heuristic proposer suggested"} {fe.decisions.length} features; each was tested with {fe.validation}.
              {" "}Probe {fe.metric}: <b>{fmt(fe.baseline_score, 4)} → {fmt(fe.final_score, 4)}</b>
              {lift !== null && <> ({lift >= 0 ? "+" : ""}{lift.toFixed(4)})</>}.
            </>}>
            <div className="overflow-x-auto">
              <table className="w-full text-[13px]">
                <thead>
                  <tr className="text-left text-[11px] uppercase tracking-wide text-[var(--color-outline)]">
                    <th className="py-2 pr-3">Decision</th><th className="pr-3">Feature</th><th className="pr-3">Expression</th>
                    <th className="pr-3 text-right">Gain</th><th className="pr-3">Folds</th><th>Why</th>
                  </tr>
                </thead>
                <tbody>
                  {fe.decisions.map((d) => {
                    const s = STATUS_STYLE[d.status];
                    return (
                      <tr key={d.name + d.expression} className="border-t border-[var(--color-outline-variant)]/30 align-top">
                        <td className="py-2 pr-3 whitespace-nowrap font-bold">
                          <span className="material-symbols-outlined text-[16px] align-middle mr-1" style={{ color: s.color }}>{s.icon}</span>{s.label}
                        </td>
                        <td className="pr-3 py-2 font-semibold">{d.name}</td>
                        <td className="pr-3 py-2"><code className="text-[12px] bg-[var(--color-surface-container)] px-1.5 py-0.5 rounded">{d.expression}</code></td>
                        <td className="pr-3 py-2 text-right font-mono">{d.gain === null ? "-" : `${d.gain >= 0 ? "+" : ""}${d.gain.toFixed(4)}`}</td>
                        <td className="pr-3 py-2 font-mono">{d.folds_improved ?? "-"}</td>
                        <td className="py-2 text-[var(--color-outline)]">{d.status === "kept" ? d.rationale : d.reason ?? d.rationale}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
      {tuning && (
        <div className={fe?.enabled ? "" : "xl:col-span-3"}>
          <Card icon="hub" title="Model search decisions" subtitle="What the critic accepted or rejected, and why.">
            <ul className="space-y-3 text-[13px]">
              <li><b>Best single model:</b> {tuning.best_single_model ?? tuning.model_name} (CV {tuning.metric} {fmt(tuning.single_model_cv_score ?? tuning.cv_score, 4)})</li>
              {(tuning.ensembles ?? []).map((e) => (
                <li key={e.model_name}>
                  <span className="material-symbols-outlined text-[16px] align-middle mr-1"
                    style={{ color: e.selected ? "#0aac23" : "#8f8a81" }}>{e.selected ? "check_circle" : "remove_circle"}</span>
                  <b>{e.kind === "voting" ? "Soft-voting" : "Stacking"} ensemble</b>: CV {fmt(e.cv_mean, 4)} ± {fmt(e.cv_std, 3)}
                  {" "}{e.selected ? "- selected" : "- rejected (needs a clear gain to justify 3× the cost)"}
                </li>
              ))}
              {tuning.class_weighted && <li><b>Imbalanced target:</b> trained with balanced class weights.</li>}
              {tuning.threshold !== null && tuning.threshold !== undefined && (
                <li><b>Decision threshold:</b> {tuning.threshold.toFixed(2)}, chosen on out-of-fold predictions ({tuning.threshold_objective}).</li>
              )}
              <li className="pt-2 border-t border-[var(--color-outline-variant)]/30"><b>Deployed:</b> {tuning.model_name}</li>
            </ul>
          </Card>
        </div>
      )}
    </div>
  );
}
