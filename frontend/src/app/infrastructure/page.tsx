"use client";


import { API_BASE_URL } from "@/config";
import { useState, useEffect } from "react";

export default function InfrastructurePage() {
  const [metrics, setMetrics] = useState({
    cpu_usage: 0,
    memory_usage: 0,
    memory_used_gb: 0,
    cpu_count: 0,
    active_nodes: null as number | null,
    queued_runs: null as number | null,
    running_experiments: 0,
  });

  useEffect(() => {
    const fetchMetrics = () => {
      fetch(`${API_BASE_URL}/api/v1/infrastructure/metrics`)
        .then(res => res.json())
        .then(data => setMetrics(data))
        .catch(e => console.error("Failed to fetch metrics", e));
    };
    
    fetchMetrics();
    const interval = setInterval(fetchMetrics, 3000);
    return () => clearInterval(interval);
  }, []);
  const healthy = (metrics.active_nodes ?? 0) > 0;
  return (
    <div className="flex flex-col h-full min-h-0 pt-2 md:pt-4">
      {/* ── Header ── */}
      <div className="flex flex-col md:flex-row md:justify-between md:items-end mb-3 gap-2 shrink-0">
        <div>
          <h1
            className="text-4xl font-bold text-[var(--color-on-surface)] mb-2"
            style={{ letterSpacing: "-0.02em" }}
          >
            Pipeline Infrastructure
          </h1>
          <p className="text-base text-[var(--color-on-surface-variant)] max-w-2xl leading-6">
            Real-time telemetry and resource allocation for NeuralFlow orchestrator nodes.
          </p>
        </div>
        <div className="flex items-center gap-3 bg-[var(--color-surface-container)] px-4 py-2 rounded-xl">
          <span className="relative flex h-3 w-3">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[var(--color-primary)] opacity-75"></span>
            <span className="relative inline-flex rounded-full h-3 w-3 bg-[var(--color-primary)]"></span>
          </span>
          <span className="text-[13px] tracking-[0.05em] font-medium text-[var(--color-on-surface)]">
            {healthy ? "Cluster healthy" : "Degraded: no worker reachable"}
          </span>
        </div>
      </div>

      {/* ── High-Level Node Stages ── */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3 mb-3 shrink-0 hidden sm:grid">
        {[
          { icon: "dns", title: "Celery Workers", status: metrics.active_nodes == null ? "Unreachable" : `${metrics.active_nodes} online`, color: metrics.active_nodes ? "var(--color-primary)" : "var(--color-error)" },
          { icon: "queue", title: "Queued Runs", status: metrics.queued_runs == null ? "n/a" : `${metrics.queued_runs}`, color: "var(--color-outline)" },
          { icon: "model_training", title: "Running Experiments", status: `${metrics.running_experiments}`, color: metrics.running_experiments ? "var(--color-primary)" : "var(--color-outline)" },
          { icon: "memory", title: "Host Cores", status: `${metrics.cpu_count}`, color: "var(--color-outline)" },
        ].map((stage, idx) => (
          <div key={idx} className="bg-[var(--color-surface-container-lowest)] rounded-xl p-4 shadow-sm border border-[var(--color-outline-variant)]/10 flex flex-col gap-3">
            <div className="flex justify-between items-start">
              <div className="w-10 h-10 rounded-lg bg-[var(--color-surface-container)] flex items-center justify-center">
                <span className="material-symbols-outlined text-[var(--color-on-surface-variant)] text-xl">
                  {stage.icon}
                </span>
              </div>
              <span className="text-[11px] font-bold uppercase tracking-wider" style={{ color: stage.color }}>
                {stage.status}
              </span>
            </div>
            <h3 className="text-base font-semibold text-[var(--color-on-surface)]" style={{ letterSpacing: "-0.01em" }}>
              {stage.title}
            </h3>
          </div>
        ))}
      </div>

      {/* ── System Resources ── */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-3 flex-1 min-h-0 overflow-hidden">
        {/* ── Node Telemetry Details ── */}
        <div className="lg:col-span-2 bg-[var(--color-surface-container-lowest)] rounded-xl shadow-sm border border-[var(--color-outline-variant)]/10 flex flex-col h-full min-h-0">
          <div className="px-4 py-3 border-b border-[var(--color-outline-variant)]/10 flex justify-between items-center shrink-0">
            <h2 className="text-lg font-semibold text-[var(--color-on-surface)]" style={{ letterSpacing: "-0.01em" }}>
              Active Compute Nodes
            </h2>
            <a href={`${API_BASE_URL}/docs`} target="_blank" rel="noreferrer" className="text-[var(--color-primary)] text-[13px] tracking-[0.05em] font-medium hover:underline">
              API docs
            </a>
          </div>
          <div className="p-4 space-y-4 flex-1 overflow-hidden flex flex-col justify-center">
            {[
              { label: `Host CPU (${metrics.cpu_count} cores)`, value: `${metrics.cpu_usage.toFixed(1)}%`, width: `${metrics.cpu_usage}%`, color: "bg-[var(--color-tertiary)]" },
              { label: "Memory Allocation", value: `${metrics.memory_usage.toFixed(1)}%`, width: `${metrics.memory_usage}%`, color: "bg-[var(--color-primary-container)]" },
              { label: "Memory In Use", value: `${metrics.memory_used_gb.toFixed(1)} GB`, width: `${metrics.memory_usage}%`, color: "bg-[var(--color-primary)]" },
            ].map((resource) => (
              <div key={resource.label}>
                <div className="flex justify-between text-[13px] tracking-[0.05em] font-medium mb-2">
                  <span className="text-[var(--color-on-surface-variant)] font-[var(--font-geist)]">{resource.label}</span>
                  <span className="text-[var(--color-on-surface)] font-[var(--font-geist)]">{resource.value}</span>
                </div>
                <div className="w-full bg-[var(--color-surface-container)] rounded-full h-2 overflow-hidden">
                  <div className={`${resource.color} h-2 rounded-full transition-all duration-700`} style={{ width: resource.width }}></div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[var(--color-surface-container-lowest)] rounded-xl p-4 shadow-sm border border-[var(--color-outline-variant)]/10 flex flex-col justify-center items-center text-center h-full min-h-0">
          <div className="w-16 h-16 rounded-full bg-[var(--color-surface-container)] flex items-center justify-center text-[var(--color-primary)] mb-3">
            <span className="material-symbols-outlined text-3xl">{healthy ? "check_circle" : "warning"}</span>
          </div>
          <h4 className="text-xl font-semibold text-[var(--color-on-surface)] mb-2" style={{ letterSpacing: "-0.01em" }}>
            {healthy ? "System healthy" : "Workers unavailable"}
          </h4>
          <p className="text-sm text-[var(--color-on-surface-variant)] mb-5 leading-5">
            {healthy
              ? `${metrics.active_nodes} Celery worker(s) answering pings.`
              : "Runs will queue until a Celery worker connects to Redis."}
          </p>
          <div className="bg-[#F9FAFB] dark:bg-[var(--color-surface-container)] rounded-lg p-3 w-full mt-auto">
            <p className="text-[13px] tracking-[0.05em] text-[var(--color-on-surface-variant)] font-[var(--font-geist)]">Queued runs: {metrics.queued_runs ?? "n/a"}</p>
            <p className="text-[13px] tracking-[0.05em] text-[var(--color-on-surface-variant)] font-[var(--font-geist)] mt-1">Running experiments: {metrics.running_experiments}</p>
          </div>
        </div>
      </section>
    </div>
  );
}
