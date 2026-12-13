"use client";

import { API_BASE_URL } from "@/config";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import {
  Button, ConfirmButton, EmptyState, LinkButton, PageHeader, Skeleton, Stat, panelClass, relativeTime, runPath, useToast,
} from "@/components/ui";

interface Model { id: string; session_id: string; name: string; version: string; score: number | null; metric: string; status: string; created_at: string }
interface Experiment { id: string; objective: string; task_type?: string | null; target_column?: string | null; n_rows?: number | null }

const FAMILY_ICON: [RegExp, string][] = [
  [/ensemble/i, "hub"], [/forest|trees|boost|lightgbm|xgb|catboost/i, "park"], [/logistic|linear|ridge|lasso|elastic/i, "show_chart"],
  [/svm|svr|svc/i, "scatter_plot"], [/knn|neighbo/i, "grain"], [/k-?means|cluster/i, "bubble_chart"],
];
const iconFor = (name: string) => FAMILY_ICON.find(([re]) => re.test(name))?.[1] ?? "neurology";

export default function ModelsPage() {
  const router = useRouter();
  const toast = useToast();
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const { data: models = [], isLoading, refetch } = useQuery<Model[]>({
    queryKey: ["models"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/models`)).json(),
  });
  const { data: experiments = [] } = useQuery<Experiment[]>({
    queryKey: ["experiments"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/experiments`)).json(),
  });
  const byId = useMemo(() => Object.fromEntries(experiments.map((e) => [e.id, e])), [experiments]);
  const shown = models.filter((m) => {
    const e = byId[m.session_id];
    const n = q.trim().toLowerCase();
    return !n || [m.name, m.id, e?.objective, e?.target_column].some((v) => v?.toLowerCase().includes(n));
  });
  const families = new Set(models.map((m) => m.name.replace(/ pipeline$/, ""))).size;

  const remove = async (id: string) => {
    await fetch(`${API_BASE_URL}/api/v1/models/${id}`, { method: "DELETE" });
    qc.invalidateQueries({ queryKey: ["models"] });
    toast({ tone: "success", title: "Removed from the registry", body: "The run and its artifacts are kept under Experiments." });
  };

  return (
    <div className="max-w-[1320px] w-full mx-auto px-1 md:px-4 py-4 pb-24">
      <PageHeader eyebrow="Deploy" title="Model registry"
        description="Every finished run registers its fitted pipeline here. Each one is already live on the predict API, and each exports as a standalone service."
        actions={<>
          <Button icon="refresh" onClick={() => refetch()}>Refresh</Button>
          <LinkButton href="/" variant="primary" icon="add">Train a model</LinkButton>
        </>} />

      <div className="grid grid-cols-2 lg:grid-cols-3 gap-4 mb-8">
        {isLoading ? [0, 1, 2].map((i) => <Skeleton key={i} className="h-[118px] !rounded-xl" />) : <>
          <Stat label="Registered models" value={models.length} icon="inventory_2" sub="served at /api/v1/predict/{id}" accent />
          <Stat label="Model families" value={families} icon="category" sub="distinct winning algorithms" />
          <Stat label="Latest" value={models[0] ? relativeTime(models[0].created_at) : "-"} icon="history" sub={models[0]?.name.replace(/ pipeline$/, "") ?? "no models yet"} />
        </>}
      </div>

      {models.length > 3 && (
        <label className="flex items-center gap-2 h-10 px-4 mb-4 rounded-lg bg-white/75 border border-white shadow-[0_6px_18px_-12px_rgba(0,0,0,0.3)] max-w-md focus-within:ring-2 focus-within:ring-[var(--color-primary)]/40">
          <span className="material-symbols-outlined text-[19px] text-[var(--color-outline)]">search</span>
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search models" className="bg-transparent outline-none text-[13px] w-full" />
        </label>
      )}

      {isLoading ? (
        <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-[300px] !rounded-xl" />)}</div>
      ) : models.length === 0 ? (
        <EmptyState icon="inventory_2" title="The registry is empty" body="Finish a run and its pipeline appears here, ready to serve and export."
          action={<LinkButton href="/" variant="gold" icon="add">Train your first model</LinkButton>} />
      ) : (
        <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">
          <AnimatePresence initial={false}>
            {shown.map((m, i) => {
              const e = byId[m.session_id];
              const endpoint = `${API_BASE_URL}/api/v1/predict/${m.id}`;
              return (
                <motion.article key={m.id} layout initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.96 }}
                  transition={{ delay: Math.min(i, 8) * 0.04 }}
                  className={`${panelClass} group p-6 flex flex-col hover:-translate-y-0.5 transition-transform duration-300`}>
                  <div className="flex items-start justify-between gap-3">
                    <div className="w-12 h-12 rounded-lg bg-gradient-to-br from-[#f3e2a6] to-[#d4af37] text-white flex items-center justify-center shadow-[0_8px_18px_-8px_rgba(212,175,55,0.9)]">
                      <span className="material-symbols-outlined icon-fill text-[24px]">{iconFor(m.name)}</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span className="inline-flex items-center gap-1.5 h-6 px-2.5 rounded-md bg-[#0aac23]/10 text-[#13692a] text-[11px] font-semibold">
                        <span className="w-1.5 h-1.5 rounded-full bg-[#0aac23]" />Live
                      </span>
                      <span className="h-6 px-2 rounded-md bg-black/[0.05] text-[11px] font-semibold text-[var(--color-on-surface-variant)] flex items-center">{m.version}</span>
                    </div>
                  </div>
                  <h3 className="text-[17px] font-semibold tracking-[-0.01em] mt-4 leading-tight">{m.name.replace(/ pipeline$/, "")}</h3>
                  <p className="text-[12.5px] text-[var(--color-on-surface-variant)] mt-1 line-clamp-2 min-h-[2.5em]" title={e?.objective}>
                    {e?.objective ?? "Pipeline"}{e?.target_column ? <> · predicts <code className="text-[var(--color-on-background)]">{e.target_column}</code></> : null}
                  </p>

                  <div className="mt-5 flex items-end justify-between rounded-lg bg-white/70 border border-black/[0.05] px-4 py-3">
                    <div>
                      <div className="text-[11px] uppercase tracking-[0.12em] text-[var(--color-outline)] font-semibold">Holdout {m.metric}</div>
                      <div className="text-[28px] font-semibold tabular-nums tracking-[-0.02em] leading-tight">{m.score != null ? Number(m.score).toFixed(4) : "-"}</div>
                    </div>
                    <div className="text-right text-[11.5px] text-[var(--color-outline)] leading-relaxed">
                      {e?.task_type && <div className="capitalize">{e.task_type}</div>}
                      <div>{e?.n_rows ? `${e.n_rows.toLocaleString()} rows · ` : ""}{relativeTime(m.created_at)}</div>
                    </div>
                  </div>

                  <button onClick={async () => { await navigator.clipboard.writeText(endpoint); toast({ tone: "success", title: "Endpoint copied", body: endpoint }); }}
                    className="mt-3 flex items-center gap-2 h-9 px-3 rounded-xl bg-[#15151a] text-white/80 hover:text-white text-[11.5px] font-mono transition-colors" title="Copy predict endpoint">
                    <span className="text-[#e9cf7c] font-semibold">POST</span>
                    <span className="truncate">/api/v1/predict/{m.id.slice(0, 8)}…</span>
                    <span className="material-symbols-outlined text-[15px] ml-auto">content_copy</span>
                  </button>

                  <div className="mt-4 pt-4 border-t border-black/[0.06] flex items-center gap-1.5">
                    <LinkButton href={`${API_BASE_URL}/api/v1/export/${m.session_id}`} download size="sm" variant="primary" icon="deployed_code">Export</LinkButton>
                    <Button size="sm" icon="open_in_full" onClick={() => router.push(runPath(m.session_id))}>Open</Button>
                    <Button size="sm" icon="science" onClick={() => router.push(runPath(m.session_id, "lab"))}>Try it</Button>
                    <a href={`${API_BASE_URL}/api/v1/download/model/${m.session_id}`} download title="Download model.joblib"
                      className="w-8 h-8 rounded-lg flex items-center justify-center text-[var(--color-outline)] hover:text-[var(--color-on-background)] hover:bg-black/5 ml-auto">
                      <span className="material-symbols-outlined text-[18px]">download</span>
                    </a>
                    <ConfirmButton onConfirm={() => remove(m.id)} label="Remove from registry" />
                  </div>
                </motion.article>
              );
            })}
          </AnimatePresence>
        </div>
      )}
    </div>
  );
}
