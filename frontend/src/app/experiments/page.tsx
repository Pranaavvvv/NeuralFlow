"use client";

import { API_BASE_URL } from "@/config";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import {
  Button, ConfirmButton, EmptyState, LinkButton, PageHeader, Segmented, Skeleton, Stat, StatusPill,
  duration, panelClass, runPath, relativeTime, useToast,
} from "@/components/ui";

interface Experiment {
  id: string; objective: string; metric: string; status: string; created_at: string;
  best_model?: string | null; holdout_score?: number | null; score?: number | null; error?: string | null;
  task_type?: string | null; target_column?: string | null; n_rows?: number | null; duration_s?: number | null;
}

type Filter = "all" | "completed" | "running" | "failed";
const TASK_ICON: Record<string, string> = { classification: "category", regression: "show_chart", clustering: "bubble_chart" };

export default function ExperimentsPage() {
  const router = useRouter();
  const toast = useToast();
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<"newest" | "score">("newest");
  const [picked, setPicked] = useState<string[]>([]);

  const { data: experiments = [], isLoading, refetch, isFetching } = useQuery<Experiment[]>({
    queryKey: ["experiments"],
    queryFn: async () => (await fetch(`${API_BASE_URL}/api/v1/experiments`)).json(),
    refetchInterval: (query) => ((query.state.data as Experiment[] | undefined)?.some((e) => e.status === "running" || e.status === "queued") ? 4000 : false),
  });

  const counts = useMemo(() => ({
    all: experiments.length,
    completed: experiments.filter((e) => e.status === "completed").length,
    running: experiments.filter((e) => e.status === "running" || e.status === "queued").length,
    failed: experiments.filter((e) => e.status === "failed" || e.status === "cancelled").length,
  }), [experiments]);

  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    let list = experiments.filter((e) => {
      if (filter === "completed" && e.status !== "completed") return false;
      if (filter === "running" && !(e.status === "running" || e.status === "queued")) return false;
      if (filter === "failed" && !(e.status === "failed" || e.status === "cancelled")) return false;
      if (!needle) return true;
      return [e.id, e.objective, e.best_model, e.target_column, e.task_type].some((v) => v?.toLowerCase().includes(needle));
    });
    if (sort === "score") list = [...list].sort((a, b) => (b.holdout_score ?? -Infinity) - (a.holdout_score ?? -Infinity));
    return list;
  }, [experiments, q, filter, sort]);

  const durations = experiments.map((e) => e.duration_s).filter((d): d is number => d != null).sort((a, b) => a - b);
  const median = durations.length ? durations[Math.floor(durations.length / 2)] : null;

  const remove = async (id: string) => {
    await fetch(`${API_BASE_URL}/api/v1/experiments/${id}`, { method: "DELETE" });
    setPicked((p) => p.filter((x) => x !== id));
    qc.invalidateQueries({ queryKey: ["experiments"] });
    toast({ tone: "success", title: "Experiment deleted", body: `#${id.slice(0, 8)} and its artifacts were removed.` });
  };
  const togglePick = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length >= 4 ? p : [...p, id]));

  return (
    <div className="max-w-[1320px] w-full mx-auto px-1 md:px-4 py-4 pb-24">
      <PageHeader eyebrow="Workspace" title="Experiments"
        description="Every run, its selected model and its score on rows it never saw. Open one to explore it, or pick up to four to compare."
        actions={<>
          <Button icon="refresh" onClick={() => refetch()} className={isFetching ? "[&>span]:animate-spin" : ""}>Refresh</Button>
          <LinkButton href="/" variant="primary" icon="add">New run</LinkButton>
        </>} />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        {isLoading ? [0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-[118px] !rounded-xl" />) : <>
          <Stat label="Total runs" value={counts.all} icon="science" sub={`${counts.completed} completed`} accent />
          <Stat label="Success rate" value={counts.all - counts.running > 0 ? `${Math.round((100 * counts.completed) / (counts.all - counts.running))}%` : "-"} icon="task_alt" sub={`${counts.failed} failed or cancelled`} />
          <Stat label="Running now" value={counts.running} icon="pending" sub={counts.running ? "auto-refreshing" : "worker idle"} />
          <Stat label="Median run time" value={duration(median)} icon="timer" sub="end to end, per run" />
        </>}
      </div>

      {/* toolbar */}
      <div className="flex flex-wrap items-center gap-3 mb-4">
        <label className="flex items-center gap-2 h-10 px-4 rounded-lg bg-white/75 border border-white shadow-[0_6px_18px_-12px_rgba(0,0,0,0.3)] flex-1 min-w-[240px] max-w-md focus-within:ring-2 focus-within:ring-[var(--color-primary)]/40">
          <span className="material-symbols-outlined text-[19px] text-[var(--color-outline)]">search</span>
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search goal, model, target or ID"
            className="bg-transparent outline-none text-[13px] w-full placeholder:text-[var(--color-outline)]" />
          {q && <button onClick={() => setQ("")} className="material-symbols-outlined text-[17px] text-[var(--color-outline)] hover:text-black">close</button>}
        </label>
        <Segmented layoutId="exp-filter" value={filter} onChange={setFilter}
          options={(["all", "completed", "running", "failed"] as Filter[]).map((f) => ({ value: f, label: `${f[0].toUpperCase()}${f.slice(1)} ${counts[f]}` }))} />
        <div className="ml-auto">
          <Segmented layoutId="exp-sort" value={sort} onChange={setSort} options={[{ value: "newest", label: "Newest" }, { value: "score", label: "Best score" }]} />
        </div>
      </div>

      {/* list */}
      {isLoading ? (
        <div className="space-y-2">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-[76px]" />)}</div>
      ) : experiments.length === 0 ? (
        <EmptyState icon="science" title="No experiments yet" body="Describe a goal and attach a CSV (or use a bundled sample). Every run lands here with its full report."
          action={<LinkButton href="/" variant="gold" icon="add">Start your first run</LinkButton>} />
      ) : shown.length === 0 ? (
        <EmptyState icon="filter_alt_off" title="Nothing matches" body="Try a different search or status filter." action={<Button onClick={() => { setQ(""); setFilter("all"); }}>Clear filters</Button>} />
      ) : (
        <div className={`${panelClass} p-2`}>
          <div className="hidden md:grid grid-cols-[36px_minmax(0,2.4fr)_minmax(0,1.2fr)_minmax(0,1fr)_110px_120px] gap-4 px-4 py-2.5 text-[11px] uppercase tracking-[0.1em] text-[var(--color-outline)] font-semibold">
            <span /><span>Experiment</span><span>Selected model</span><span>Holdout</span><span>Status</span><span className="text-right">Actions</span>
          </div>
          <AnimatePresence initial={false}>
            {shown.map((e, i) => {
              const isPicked = picked.includes(e.id);
              const canPick = e.status === "completed";
              return (
                <motion.div key={e.id} layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, x: -20 }}
                  transition={{ delay: Math.min(i, 10) * 0.025 }}
                  onClick={() => router.push(runPath(e.id))}
                  className={`group grid grid-cols-[36px_1fr] md:grid-cols-[36px_minmax(0,2.4fr)_minmax(0,1.2fr)_minmax(0,1fr)_110px_120px] gap-x-4 gap-y-2 items-center px-4 py-3.5 rounded-xl cursor-pointer transition-colors ${isPicked ? "bg-[var(--color-primary)]/[0.09]" : "hover:bg-white/80"}`}>
                  <button disabled={!canPick} onClick={(ev) => { ev.stopPropagation(); togglePick(e.id); }} title={canPick ? "Select to compare" : "Only completed runs can be compared"}
                    aria-label="Select to compare" aria-pressed={isPicked}
                    className={`w-5 h-5 rounded-md border-2 flex items-center justify-center transition-all ${isPicked ? "bg-[var(--color-primary)] border-[var(--color-primary)]" : "border-[var(--color-outline-variant)] group-hover:border-[var(--color-outline)]"} disabled:opacity-30`}>
                    {isPicked && <span className="material-symbols-outlined text-white text-[15px] font-bold">check</span>}
                  </button>
                  <div className="min-w-0 flex items-center gap-3">
                    <div className="hidden sm:flex w-10 h-10 shrink-0 rounded-lg bg-white shadow-sm items-center justify-center">
                      <span className="material-symbols-outlined text-[20px] text-[var(--color-primary)]">{TASK_ICON[e.task_type ?? ""] ?? "science"}</span>
                    </div>
                    <div className="min-w-0">
                      <div className="text-[14px] font-semibold truncate text-[var(--color-on-background)]" title={e.objective}>{e.objective}</div>
                      <div className="text-[12px] text-[var(--color-outline)] truncate">
                        {e.target_column ? <><code className="text-[var(--color-on-surface-variant)]">{e.target_column}</code> · </> : null}
                        {e.n_rows ? `${e.n_rows.toLocaleString()} rows · ` : ""}{relativeTime(e.created_at)} · <span className="font-mono">#{e.id.slice(0, 8)}</span>
                      </div>
                    </div>
                  </div>
                  <div className="col-start-2 md:col-start-auto min-w-0 text-[13px]">
                    {e.best_model ? <span className="font-medium truncate block" title={e.best_model}>{e.best_model}</span>
                      : e.status === "failed" ? <span title={e.error ?? ""} className="text-[#9b2525] truncate block">{e.error?.split("\n")[0] ?? "Failed"}</span>
                        : <span className="text-[var(--color-outline)]">-</span>}
                  </div>
                  <div className="col-start-2 md:col-start-auto">
                    {e.holdout_score != null ? (
                      <div className="flex items-baseline gap-1.5">
                        <span className="text-[17px] font-semibold tabular-nums tracking-tight">{Number(e.holdout_score).toFixed(4)}</span>
                        <span className="text-[11px] uppercase text-[var(--color-outline)] font-semibold">{e.metric}</span>
                      </div>
                    ) : <span className="text-[13px] text-[var(--color-outline)]">-</span>}
                  </div>
                  <div className="col-start-2 md:col-start-auto"><StatusPill status={e.status} /></div>
                  <div className="col-start-2 md:col-start-auto flex items-center md:justify-end gap-1" onClick={(ev) => ev.stopPropagation()}>
                    <button onClick={() => router.push(runPath(e.id))} title="Open"
                      className="w-8 h-8 rounded-lg flex items-center justify-center text-[var(--color-outline)] hover:text-[var(--color-on-background)] hover:bg-black/5">
                      <span className="material-symbols-outlined text-[18px]">open_in_full</span>
                    </button>
                    {e.status === "completed" && (
                      <a href={`${API_BASE_URL}/api/v1/export/${e.id}`} download title="Export deployable package"
                        className="w-8 h-8 rounded-lg flex items-center justify-center text-[var(--color-outline)] hover:text-[var(--color-on-background)] hover:bg-black/5">
                        <span className="material-symbols-outlined text-[18px]">deployed_code</span>
                      </a>
                    )}
                    <ConfirmButton onConfirm={() => remove(e.id)} />
                  </div>
                </motion.div>
              );
            })}
          </AnimatePresence>
        </div>
      )}

      {/* compare tray */}
      <AnimatePresence>
        {picked.length > 0 && (
          <motion.div initial={{ y: 80, opacity: 0, x: "-50%" }} animate={{ y: 0, opacity: 1, x: "-50%" }} exit={{ y: 80, opacity: 0, x: "-50%" }}
            transition={{ type: "spring", stiffness: 320, damping: 30 }}
            className="fixed bottom-16 left-1/2 z-50 flex items-center gap-4 pl-5 pr-2 h-14 rounded-lg bg-[var(--color-inverse-surface)] text-white shadow-[0_24px_50px_-20px_rgba(0,0,0,0.7)]">
            <span className="text-[13px] whitespace-nowrap"><b className="tabular-nums">{picked.length}</b> selected <span className="text-white/50">· {picked.length < 2 ? "pick at least 2" : "up to 4"}</span></span>
            <button onClick={() => setPicked([])} className="text-[12px] font-semibold text-white/60 hover:text-white">Clear</button>
            <button disabled={picked.length < 2} onClick={() => router.push(`/compare?ids=${picked.join(",")}`)}
              className="inline-flex items-center gap-1.5 h-10 px-5 rounded-lg bg-gradient-to-b from-[#e3c25a] to-[#c99d22] text-white text-[13px] font-semibold disabled:opacity-40">
              <span className="material-symbols-outlined text-[18px]">compare_arrows</span>Compare
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
