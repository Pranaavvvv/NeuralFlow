"use client";

import { API_BASE_URL } from "@/config";
import { useRef, useState } from "react";
import { Card, StatusBadge, STATUS, pct } from "./shared";

interface DriftFeature {
  feature: string; kind: string; psi: number; severity: string; ks_statistic?: number; ks_pvalue?: number;
  train_mean?: number; current_mean?: number; top_changes?: { level: string; train: number; current: number }[];
  train_missing: number; current_missing: number;
}
interface DriftReport {
  status: string; n_rows: number; reference_rows: number; drifted_features: number; total_features: number;
  source: string; method: string; features: DriftFeature[];
  prediction: { psi: number; severity: string; distribution?: { label: string; train: number; current: number }[] } | null;
}

const PSI_MAX = 0.5;

function PsiBar({ psi, severity }: { psi: number; severity: string }) {
  const w = Math.min(1, psi / PSI_MAX) * 100;
  return (
    <div className="relative w-36 h-2.5 rounded-full bg-[var(--color-surface-container)]" title={`PSI ${psi}`}>
      <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${w}%`, background: STATUS[severity]?.color }} />
      {[0.1, 0.25].map((t) => <div key={t} className="absolute -top-0.5 -bottom-0.5 w-px bg-[var(--color-outline)]" style={{ left: `${(t / PSI_MAX) * 100}%` }} />)}
    </div>
  );
}

export default function DriftPanel({ sessionId }: { sessionId: string }) {
  const [report, setReport] = useState<DriftReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const run = async (req: () => Promise<Response>) => {
    setBusy(true);
    setError(null);
    try {
      const r = await req();
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail ?? r.statusText);
      setReport(body);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const upload = (file: File) => {
    const form = new FormData();
    form.append("file", file);
    run(() => fetch(`${API_BASE_URL}/api/v1/drift/${sessionId}`, { method: "POST", body: form }));
  };

  return (
    <Card icon="query_stats" title="Drift monitoring"
      subtitle="Compare new data with the training data: PSI per column (0.1 = moderate, 0.25 = major), a KS test for numbers, and the shift in predictions."
      right={
        <div className="flex gap-2 shrink-0">
          <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
          <button disabled={busy} onClick={() => fileRef.current?.click()}
            className="bg-black text-white px-4 py-2 rounded-full text-[13px] font-bold disabled:opacity-50 flex items-center gap-1">
            <span className="material-symbols-outlined text-[16px]">upload_file</span>Check a CSV batch
          </button>
          <button disabled={busy} onClick={() => run(() => fetch(`${API_BASE_URL}/api/v1/drift/${sessionId}`))}
            className="bg-white border border-[var(--color-outline-variant)] px-4 py-2 rounded-full text-[13px] font-bold disabled:opacity-50">
            Served traffic
          </button>
        </div>
      }>
      {busy && <div className="text-[13px] text-[var(--color-outline)] font-semibold">Comparing distributions…</div>}
      {error && <div className="text-[13px] text-[var(--color-error)] font-semibold">{error}</div>}
      {!report && !busy && !error && (
        <div className="text-[13px] text-[var(--color-outline)] font-medium border-2 border-dashed border-[var(--color-outline-variant)]/50 rounded-2xl p-6 text-center">
          Upload this week&apos;s data (no target column needed), or check the rows sent to the predict API.
        </div>
      )}
      {report && !busy && (
        <div className="flex flex-col gap-5">
          <div className="flex flex-wrap items-center gap-4">
            <StatusBadge status={report.status} />
            <span className="text-[13px] font-semibold text-[var(--color-on-surface-variant)]">
              {report.drifted_features} of {report.total_features} columns shifted · {report.n_rows.toLocaleString()} rows from {report.source} vs {report.reference_rows.toLocaleString()} training rows
            </span>
          </div>
          {report.prediction && (
            <div className="bg-white/70 rounded-2xl p-4 border border-[var(--color-outline-variant)]/30 text-[13px]">
              <div className="flex items-center gap-3 mb-2">
                <b>Prediction drift</b> <span className="font-mono">PSI {report.prediction.psi}</span> <StatusBadge status={report.prediction.severity} />
              </div>
              {report.prediction.distribution && (
                <div className="flex flex-wrap gap-6">
                  {report.prediction.distribution.map((d) => (
                    <span key={d.label}>predicted <b>{d.label}</b>: {pct(d.train)} in training → <b>{pct(d.current)}</b> now</span>
                  ))}
                </div>
              )}
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                <tr className="text-left text-[11px] uppercase tracking-wide text-[var(--color-outline)]">
                  <th className="py-2 pr-3">Column</th><th className="pr-3">Status</th><th className="pr-3">PSI</th><th className="pr-3"></th>
                  <th className="pr-3">KS p-value</th><th>What changed</th>
                </tr>
              </thead>
              <tbody>
                {report.features.map((f) => (
                  <tr key={f.feature} className="border-t border-[var(--color-outline-variant)]/30">
                    <td className="py-2 pr-3 font-semibold">{f.feature}</td>
                    <td className="pr-3"><StatusBadge status={f.severity} /></td>
                    <td className="pr-3 font-mono">{f.psi.toFixed(3)}</td>
                    <td className="pr-3"><PsiBar psi={f.psi} severity={f.severity} /></td>
                    <td className="pr-3 font-mono">{f.ks_pvalue === undefined ? "-" : f.ks_pvalue < 1e-4 ? "<0.0001" : f.ks_pvalue.toFixed(4)}</td>
                    <td className="text-[var(--color-on-surface-variant)]">
                      {f.kind === "numeric"
                        ? <>mean {f.train_mean?.toPrecision(4)} → <b>{f.current_mean?.toPrecision(4)}</b></>
                        : f.top_changes?.slice(0, 2).map((c) => (
                          <span key={c.level} className="mr-3">{c.level === "__other__" ? "unseen values" : `"${c.level}"`}: {pct(c.train, 0)} → <b>{pct(c.current, 0)}</b></span>
                        ))}
                      {Math.abs(f.current_missing - f.train_missing) > 0.05 && <span className="ml-2">· missing {pct(f.train_missing, 0)} → <b>{pct(f.current_missing, 0)}</b></span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-[var(--color-outline)] font-semibold">{report.method}. Tick marks on the bars sit at 0.1 and 0.25.</p>
        </div>
      )}
    </Card>
  );
}
