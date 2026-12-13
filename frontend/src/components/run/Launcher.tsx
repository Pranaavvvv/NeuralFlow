"use client";

import { API_BASE_URL } from "@/config";
import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { useRef, useState } from "react";
import { Segmented, Toggle, useToast } from "../ui";

export interface RunOptions { feature_engineering: boolean; ensembles: boolean; search: "quick" | "balanced" | "thorough" }
export const DEFAULT_OPTIONS: RunOptions = { feature_engineering: true, ensembles: true, search: "balanced" };

export interface Dataset { sessionId: string; fileName: string; columns: string[] }

const METRICS = [
  { value: "", label: "Auto metric" },
  { value: "f1", label: "F1 (weighted)" },
  { value: "roc_auc", label: "ROC-AUC" },
  { value: "accuracy", label: "Accuracy" },
  { value: "balanced_accuracy", label: "Balanced accuracy" },
  { value: "r2", label: "R²" },
  { value: "rmse", label: "RMSE" },
  { value: "mae", label: "MAE" },
];

interface Sample { id: string; title: string; target: string; goal: string; rows: number }
type Preset = { trials: number; top_k: number; budget_s: number };

const selectCls = "appearance-none bg-white/60 backdrop-blur-md border border-[var(--color-outline-variant)]/50 pl-4 pr-9 h-9 rounded-full text-[var(--color-on-surface)] focus:outline-none focus:border-[var(--color-primary)] cursor-pointer hover:bg-white/80 transition-colors";

function Select({ value, onChange, label, children }: { value: string; onChange: (v: string) => void; label: string; children: React.ReactNode }) {
  return (
    <span className="relative inline-flex items-center">
      <select value={value} onChange={(e) => onChange(e.target.value)} aria-label={label} className={selectCls}>{children}</select>
      <span className="material-symbols-outlined absolute right-3 text-[16px] text-[var(--color-outline)] pointer-events-none">expand_more</span>
    </span>
  );
}

export default function Launcher({ onLaunch, onPreview }: {
  onLaunch: (args: { goal: string; metric: string; target: string; dataset: Dataset | null; options: RunOptions }) => Promise<void>;
  onPreview: (sessionId: string) => void;
}) {
  const toast = useToast();
  const [goal, setGoal] = useState("");
  const [metric, setMetric] = useState("");
  const [target, setTarget] = useState("");
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [options, setOptions] = useState<RunOptions>(DEFAULT_OPTIONS);
  const [showOptions, setShowOptions] = useState(false);
  const [busy, setBusy] = useState<"upload" | "launch" | null>(null);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const { data: samples = [] } = useQuery<Sample[]>({
    queryKey: ["samples"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/samples`)).json(),
    staleTime: Infinity,
  });
  const { data: sys } = useQuery<{ search_presets?: Record<string, Preset>; llm_enabled?: boolean }>({
    queryKey: ["system-config"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/system/config`)).json(),
    staleTime: Infinity,
  });
  const preset = sys?.search_presets?.[options.search];

  const upload = async (file: File) => {
    if (!file.name.toLowerCase().endsWith(".csv")) { toast({ tone: "error", title: "CSV files only", body: file.name }); return; }
    setBusy("upload");
    const sid = crypto.randomUUID();
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/upload/${sid}`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? res.statusText);
      setDataset({ sessionId: sid, fileName: file.name, columns: data.columns || [] });
      setTarget("");
      toast({ tone: "success", title: "Dataset attached", body: `${file.name} · ${data.columns?.length ?? 0} columns` });
    } catch (e) {
      toast({ tone: "error", title: "Upload rejected", body: String((e as Error).message ?? e) });
    } finally { setBusy(null); }
  };

  const loadSample = async (s: Sample) => {
    setBusy("upload");
    const sid = crypto.randomUUID();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/samples/${s.id}/load/${sid}`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? res.statusText);
      setDataset({ sessionId: sid, fileName: data.file, columns: data.columns });
      setTarget(data.target);
      setGoal(data.goal);
    } catch (e) {
      toast({ tone: "error", title: "Could not load sample", body: String((e as Error).message ?? e) });
    } finally { setBusy(null); }
  };

  const launch = async () => {
    if (!goal.trim() || busy) return;
    setBusy("launch");
    try { await onLaunch({ goal, metric, target, dataset, options }); } finally { setBusy(null); }
  };

  const changed = (Object.keys(DEFAULT_OPTIONS) as (keyof RunOptions)[]).filter((k) => options[k] !== DEFAULT_OPTIONS[k]).length;
  const executing = busy === "launch";

  return (
    <motion.section
      key="hero"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -40, filter: "blur(10px)" }}
      transition={{ duration: 0.5 }}
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={(e) => { if (e.currentTarget === e.target) setDragging(false); }}
      onDrop={(e) => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files?.[0]; if (f) upload(f); }}
      className="flex-1 w-full flex flex-col items-center justify-center text-center gap-4 md:gap-8 relative overflow-hidden px-4"
    >
      <AnimatePresence>
        {dragging && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="absolute inset-4 z-40 rounded-[40px] border-2 border-dashed border-[var(--color-primary)] bg-white/60 backdrop-blur-md flex flex-col items-center justify-center pointer-events-none">
            <span className="material-symbols-outlined text-[48px] text-[var(--color-primary)]">upload_file</span>
            <div className="text-[18px] font-semibold mt-2">Drop your CSV to attach it</div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="relative z-30 max-w-4xl w-full flex flex-col items-center px-4 sm:px-8 -translate-y-6 md:-translate-y-10">
        <h1 className="font-semibold leading-[1.08] tracking-[-0.03em] text-[var(--color-on-background)] mb-5 text-[clamp(2.5rem,5vw,4.2rem)] max-w-3xl">
          Orchestrate Intelligence <br className="hidden sm:block" />
          <span className="text-[var(--color-primary)]">for maximum impact.</span>
        </h1>

        <p className="text-[15px] sm:text-[17px] leading-[1.6] text-[var(--color-on-surface-variant)] mb-10 max-w-2xl font-medium tracking-tight">
          Define your objective. NeuralFlow autonomously handles feature engineering, model selection, tuning, and deployment so you can dominate your domain.
        </p>

        <div className="w-full glass-panel rounded-full p-2 flex flex-col md:flex-row items-center gap-2 glow-focus transition-all duration-300 shadow-[0_8px_32px_rgba(212,175,55,0.1)] mt-2">
          <div className="flex-grow flex items-center px-4 py-1 w-full">
            <span className="material-symbols-outlined text-[var(--color-primary)] mr-3 text-2xl opacity-80">search</span>
            <input
              autoFocus
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") launch(); }}
              className="w-full bg-transparent border-none focus:ring-0 focus:outline-none text-[15px] sm:text-[17px] font-medium text-[var(--color-on-background)] placeholder-[var(--color-outline)]/80 h-12"
              placeholder="Predict customer churn based on the attached dataset..."
              type="text"
            />
            <input type="file" className="hidden" ref={fileRef} accept=".csv"
              onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
            <button
              onClick={() => fileRef.current?.click()}
              disabled={busy !== null}
              className={`ml-2 w-10 h-10 rounded-full flex items-center justify-center transition-all shrink-0 shadow-sm ${dataset ? "bg-gradient-to-br from-[var(--color-primary)] to-[var(--color-primary-fixed-dim)] text-[var(--color-on-primary)]" : "bg-[var(--color-surface)] text-[var(--color-on-surface-variant)] hover:text-[var(--color-primary)] border border-[var(--color-outline-variant)]/40 hover:border-[var(--color-primary)]"}`}
              title="Attach dataset (.csv), or drop it anywhere"
            >
              <span className={`material-symbols-outlined text-[20px] ${busy === "upload" ? "animate-spin" : ""}`}>{busy === "upload" ? "progress_activity" : "attach_file"}</span>
            </button>
          </div>

          <div className="flex flex-col sm:flex-row gap-2 w-full md:w-auto px-2 md:px-0 pb-2 md:pb-0">
            <button
              onClick={launch}
              disabled={executing || !goal.trim()}
              className={`group overflow-hidden relative ${executing ? "bg-[var(--color-surface-container-highest)] text-[var(--color-outline)]" : "bg-[var(--color-on-background)] text-white hover:bg-[var(--color-inverse-surface)] shadow-[0_4px_16px_rgba(0,0,0,0.12)]"} px-6 rounded-full text-[13px] font-medium transition-all duration-500 flex items-center gap-2 w-full sm:w-auto justify-center h-12 disabled:cursor-not-allowed`}
            >
              <div className="relative h-[20px] overflow-hidden flex items-center">
                <div className={`flex flex-col transition-transform duration-500 ease-[cubic-bezier(0.25,0.1,0.25,1)] ${executing ? "" : "group-hover:-translate-y-1/2"}`}>
                  <span className="h-[20px] flex items-center whitespace-nowrap">{executing ? "Synthesizing..." : "Start synthesis"}</span>
                  <span className="h-[20px] flex items-center whitespace-nowrap">{executing ? "Synthesizing..." : "Start synthesis"}</span>
                </div>
              </div>
              {!executing && (
                <div className="w-7 h-7 bg-white rounded-full flex items-center justify-center ml-1">
                  <span className="material-symbols-outlined text-[var(--color-on-background)] text-[16px] transition-transform duration-500 ease-[cubic-bezier(0.25,0.1,0.25,1)] group-hover:-rotate-45">arrow_forward</span>
                </div>
              )}
            </button>
          </div>
        </div>

        {/* Secondary controls */}
        <div className="mt-5 flex flex-wrap items-center gap-2.5 justify-center text-[13px] font-medium">
          <Select value={metric} onChange={setMetric} label="Metric to optimise">
            {METRICS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </Select>
          {dataset && dataset.columns.length > 0 && (
            <Select value={target} onChange={setTarget} label="Target column">
              <option value="">Target: infer from goal</option>
              {dataset.columns.map((c) => <option key={c} value={c}>Target: {c}</option>)}
            </Select>
          )}
          <button onClick={() => setShowOptions((v) => !v)} aria-expanded={showOptions}
            className={`inline-flex items-center gap-1.5 h-9 px-4 rounded-full border backdrop-blur-md transition-all ${showOptions ? "bg-[var(--color-on-background)] text-white border-transparent" : "bg-white/60 border-[var(--color-outline-variant)]/50 text-[var(--color-on-surface)] hover:bg-white/80"}`}>
            <span className="material-symbols-outlined text-[17px]">tune</span>
            Run options
            {changed > 0 && <span className={`ml-0.5 w-5 h-5 rounded-full text-[11px] font-bold flex items-center justify-center ${showOptions ? "bg-white text-black" : "bg-[var(--color-primary)] text-white"}`}>{changed}</span>}
          </button>
        </div>

        <AnimatePresence initial={false}>
          {showOptions && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}
              transition={{ type: "spring", stiffness: 260, damping: 30 }} className="w-full max-w-2xl overflow-hidden">
              <div className="mt-4 p-4 rounded-xl bg-white/55 backdrop-blur-xl border border-white/80 shadow-[0_18px_48px_-24px_rgba(74,60,16,0.25)] text-left">
                <div className="grid sm:grid-cols-2 gap-2.5">
                  <Toggle icon="auto_fix_high" label="AI feature agent" checked={options.feature_engineering}
                    onChange={(v) => setOptions((o) => ({ ...o, feature_engineering: v }))}
                    description={`${sys?.llm_enabled ? "LLM" : "Heuristic"} proposes features; each one is kept only if it beats CV.`} />
                  <Toggle icon="hub" label="Ensembles" checked={options.ensembles}
                    onChange={(v) => setOptions((o) => ({ ...o, ensembles: v }))}
                    description="Try voting and stacking of the top 3 models; kept only if they win." />
                </div>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-3 px-1.5">
                  <div>
                    <div className="text-[13px] font-semibold text-[var(--color-on-background)]">Search depth</div>
                    <div className="text-[12px] text-[var(--color-on-surface-variant)] tabular-nums">
                      {preset ? `${preset.trials} Optuna trials × top ${preset.top_k} · up to ${Math.round(preset.budget_s / 60)} min` : "Tuning effort"}
                    </div>
                  </div>
                  <Segmented layoutId="search-depth" value={options.search} onChange={(v) => setOptions((o) => ({ ...o, search: v }))}
                    options={[{ value: "quick", label: "Quick" }, { value: "balanced", label: "Balanced" }, { value: "thorough", label: "Thorough" }]} />
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {dataset ? (
          <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-6 flex items-center gap-2 justify-center">
            <div className="flex items-center gap-3 bg-white/60 backdrop-blur-md border border-[var(--color-outline-variant)]/50 pl-4 pr-2 h-9 rounded-full text-[13px] font-medium text-[var(--color-on-surface)] shadow-sm">
              <span className="material-symbols-outlined text-[16px] text-[var(--color-primary)]">description</span>
              <span className="truncate max-w-[220px]">{dataset.fileName}</span>
              <span className="text-[var(--color-outline)] text-[12px]">{dataset.columns.length} cols</span>
              <div className="w-px h-3 bg-[var(--color-outline-variant)]" />
              <button onClick={() => onPreview(dataset.sessionId)} className="text-[var(--color-on-background)] hover:text-[var(--color-primary)] flex items-center gap-1 font-semibold transition-colors">
                <span className="material-symbols-outlined text-[14px]">visibility</span>Preview
              </button>
              <button onClick={() => { setDataset(null); setTarget(""); }} title="Remove dataset"
                className="w-6 h-6 rounded-full flex items-center justify-center text-[var(--color-outline)] hover:bg-black/5 hover:text-[var(--color-on-background)]">
                <span className="material-symbols-outlined text-[15px]">close</span>
              </button>
            </div>
          </motion.div>
        ) : samples.length > 0 && (
          <div className="mt-6 flex flex-wrap items-center gap-2 justify-center text-[13px]">
            <span className="text-[var(--color-outline)] font-medium mr-1">No data handy? Try</span>
            {samples.map((s) => (
              <button key={s.id} onClick={() => loadSample(s)} disabled={busy !== null}
                className="group inline-flex items-center gap-1.5 h-8 px-3.5 rounded-full bg-white/50 hover:bg-white border border-[var(--color-outline-variant)]/40 hover:border-[var(--color-primary)]/60 font-medium text-[var(--color-on-surface)] transition-all">
                <span className="material-symbols-outlined text-[15px] text-[var(--color-primary)]">dataset</span>
                {s.title}
                <span className="text-[var(--color-outline)] text-[11px]">{s.rows.toLocaleString()} rows</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </motion.section>
  );
}
