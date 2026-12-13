"use client";

import type { ReactNode } from "react";

// Validated categorical slots (dataviz reference palette, light surface): fixed order, never cycled.
export const SERIES = ["#257de0", "#f47230", "#00b894"] as const;
// Diverging pair for signed contributions: up (towards the outcome) vs down.
export const UP = "#f47230";
export const DOWN = "#257de0";
// Status colours: always paired with an icon and a text label.
export const STATUS: Record<string, { color: string; icon: string; label: string }> = {
  stable: { color: "#0aac23", icon: "check_circle", label: "Stable" },
  moderate: { color: "#f18a59", icon: "warning", label: "Moderate shift" },
  major: { color: "#dc3c3d", icon: "error", label: "Major shift" },
};

export const GRID = "rgba(0,0,0,0.06)";
export const AXIS_TICK = { fill: "var(--color-outline)", fontSize: 12, fontWeight: 600 };
export const TOOLTIP_STYLE = {
  backgroundColor: "var(--color-inverse-surface)",
  border: "none",
  borderRadius: "12px",
  color: "var(--color-inverse-on-surface)",
  fontWeight: 600,
  fontSize: 12,
};

export function Card({ icon, title, subtitle, children, right }: {
  icon: string; title: string; subtitle?: ReactNode; children: ReactNode; right?: ReactNode;
}) {
  return (
    <div className="bg-white/50 backdrop-blur-xl rounded-[32px] shadow-[0_8px_32px_rgba(0,0,0,0.03)] p-8 border border-white">
      <div className="flex items-start justify-between gap-4 mb-5">
        <div>
          <h3 className="text-[17px] font-bold text-[var(--color-on-background)] flex items-center gap-3">
            <span className="material-symbols-outlined text-[20px] text-[var(--color-primary)]">{icon}</span>
            {title}
          </h3>
          {subtitle && <p className="text-[13px] text-[var(--color-outline)] font-medium mt-1">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </div>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const s = STATUS[status] ?? STATUS.stable;
  return (
    <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-bold uppercase tracking-wide bg-white border"
      style={{ borderColor: s.color, color: "var(--color-on-background)" }}>
      <span className="material-symbols-outlined text-[14px]" style={{ color: s.color }}>{s.icon}</span>
      {s.label}
    </span>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="flex flex-wrap gap-4 text-[12px] font-semibold text-[var(--color-on-surface-variant)]">
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1.5">
          <span className="inline-block w-4 h-0 border-t-2" style={{ borderColor: i.color, borderStyle: i.dashed ? "dashed" : "solid" }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}

export const fmt = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined || Number.isNaN(v) ? "-" : Number(v).toFixed(d);
export const pct = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined ? "-" : `${(v * 100).toFixed(d)}%`;

export type Row = Record<string, string | number | boolean | null>;

export interface SchemaEntry {
  kind: "numeric" | "categorical" | "datetime" | "text";
  min?: number; max?: number; p01?: number; p99?: number; median?: number; integer?: boolean;
  levels?: string[]; mode?: string; example?: string;
}

export interface Results {
  experiment: { status: string; best_model: string; metric: string; task_type: string; target_column: string };
  profile: { target: string; task_type: string; datetime?: string[]; text?: string[] } | null;
  tuning: {
    model_name: string; metric: string; cv_score: number; single_model_cv_score?: number; best_single_model?: string;
    ensembles?: { model_name: string; kind: string; cv_mean: number; cv_std: number; fit_seconds: number; selected: boolean }[];
    class_weighted?: boolean; threshold?: number | null; threshold_objective?: string | null;
  } | null;
  holdout: Record<string, unknown> & { confusion_matrix?: { labels: string[] | null; matrix: number[][] } } | null;
  evaluation: Evaluation | null;
  feature_engineering: FeatureReport | null;
  schema: Record<string, SchemaEntry> | null;
  serving: { threshold: number | null; tuned_threshold: number | null; classes: string[] | null; model_name: string } | null;
}

export interface SweepPoint { threshold: number; precision: number; recall: number; f1: number; accuracy: number; positive_rate: number }

export interface Evaluation {
  kind: "classification" | "regression";
  positive_class?: string;
  roc?: { fpr: number; tpr: number }[];
  roc_auc?: number;
  pr?: { recall: number; precision: number }[];
  average_precision?: number;
  prevalence?: number;
  threshold_sweep?: SweepPoint[];
  threshold?: number | null;
  scatter?: { actual: number; predicted: number; residual: number }[];
  residual_hist?: { bin: number; count: number }[];
}

export interface FeatureDecision {
  name: string; expression: string; rationale: string; source: string; status: "kept" | "rejected" | "invalid";
  gain: number | null; folds_improved: string | null; reason?: string; score_before?: number; score_after?: number;
}

export interface FeatureReport {
  enabled: boolean; source?: string; metric?: string; validation?: string; probe_models?: string[];
  baseline_score?: number; final_score?: number; decisions: FeatureDecision[]; kept: { name: string; expression: string }[];
}
