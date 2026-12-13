"use client";

import { AnimatePresence, motion } from "framer-motion";
import Link from "next/link";
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";

/* ───────────────────────────── surfaces ───────────────────────────── */

export const panelClass =
  "relative bg-white/65 backdrop-blur-xl border border-white/80 rounded-xl " +
  "shadow-[inset_0_1px_0_rgba(255,255,255,0.9),0_18px_48px_-24px_rgba(74,60,16,0.22)]";

export function Panel({ children, className = "", id }: { children: ReactNode; className?: string; id?: string }) {
  return <section id={id} className={`${panelClass} ${className}`}>{children}</section>;
}

export function PanelHeader({ icon, title, subtitle, right, tone = "gold" }: {
  icon: string; title: ReactNode; subtitle?: ReactNode; right?: ReactNode; tone?: "gold" | "ink" | "sage";
}) {
  const tones = {
    gold: "bg-gradient-to-br from-[#f3e2a6] to-[#d4af37] text-white shadow-[0_6px_16px_-6px_rgba(212,175,55,0.8)]",
    ink: "bg-[var(--color-on-background)] text-white",
    sage: "bg-[var(--color-tertiary-container)] text-[var(--color-on-tertiary-container)]",
  };
  return (
    <div className="flex flex-wrap items-start justify-between gap-4 mb-6">
      <div className="flex items-start gap-3.5 min-w-0">
        <div className={`w-10 h-10 shrink-0 rounded-lg flex items-center justify-center ${tones[tone]}`}>
          <span className="material-symbols-outlined icon-fill text-[20px]">{icon}</span>
        </div>
        <div className="min-w-0">
          <h3 className="text-[17px] font-semibold tracking-[-0.01em] text-[var(--color-on-background)] leading-tight">{title}</h3>
          {subtitle && <div className="text-[13px] text-[var(--color-on-surface-variant)] mt-1 leading-relaxed max-w-3xl">{subtitle}</div>}
        </div>
      </div>
      {right && <div className="flex items-center gap-2 shrink-0">{right}</div>}
    </div>
  );
}

export function Eyebrow({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`text-[11px] uppercase tracking-[0.14em] font-semibold text-[var(--color-outline)] ${className}`}>{children}</div>;
}

export function PageHeader({ eyebrow, title, description, actions }: {
  eyebrow: string; title: string; description?: ReactNode; actions?: ReactNode;
}) {
  return (
    <motion.header initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}
      className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-8">
      <div>
        <div className="flex items-center gap-2 mb-3">
          <span className="w-6 h-px bg-[var(--color-primary)]" />
          <Eyebrow className="!text-[var(--color-primary)]">{eyebrow}</Eyebrow>
        </div>
        <h1 className="text-[clamp(2rem,3.2vw,2.75rem)] font-semibold tracking-[-0.03em] leading-[1.05] text-[var(--color-on-background)]">{title}</h1>
        {description && <p className="text-[15px] text-[var(--color-on-surface-variant)] mt-3 max-w-2xl leading-relaxed">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </motion.header>
  );
}

/* ───────────────────────────── controls ───────────────────────────── */

type Variant = "primary" | "gold" | "ghost" | "danger" | "quiet";
const variants: Record<Variant, string> = {
  primary: "bg-[var(--color-on-background)] text-white hover:bg-black shadow-[0_8px_20px_-10px_rgba(0,0,0,0.6)]",
  gold: "bg-gradient-to-b from-[#e3c25a] to-[#c99d22] text-white shadow-[0_8px_20px_-10px_rgba(201,157,34,0.9)] hover:brightness-105",
  ghost: "bg-white/80 text-[var(--color-on-surface)] border border-[var(--color-outline-variant)]/60 hover:bg-white hover:border-[var(--color-outline-variant)]",
  danger: "bg-[#c94b4b] text-white hover:bg-[#b33b3b] shadow-[0_8px_20px_-10px_rgba(201,75,75,0.8)]",
  quiet: "text-[var(--color-on-surface-variant)] hover:text-[var(--color-on-background)] hover:bg-black/[0.04]",
};

export function Button({ children, variant = "ghost", icon, size = "md", className = "", ...rest }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; icon?: string; size?: "sm" | "md" }) {
  const sz = size === "sm" ? "h-8 px-3.5 text-[12px] gap-1.5" : "h-10 px-5 text-[13px] gap-2";
  return (
    <button {...rest}
      className={`inline-flex items-center justify-center rounded-lg font-semibold transition-all duration-200 active:scale-[0.97] disabled:opacity-45 disabled:pointer-events-none ${sz} ${variants[variant]} ${className}`}>
      {icon && <span className={`material-symbols-outlined ${size === "sm" ? "text-[16px]" : "text-[18px]"}`}>{icon}</span>}
      {children}
    </button>
  );
}

export function LinkButton({ href, children, variant = "ghost", icon, size = "md", download, external }: {
  href: string; children: ReactNode; variant?: Variant; icon?: string; size?: "sm" | "md"; download?: boolean; external?: boolean;
}) {
  const sz = size === "sm" ? "h-8 px-3.5 text-[12px] gap-1.5" : "h-10 px-5 text-[13px] gap-2";
  const cls = `inline-flex items-center justify-center rounded-lg font-semibold transition-all duration-200 active:scale-[0.97] ${sz} ${variants[variant]}`;
  const inner = <>{icon && <span className={`material-symbols-outlined ${size === "sm" ? "text-[16px]" : "text-[18px]"}`}>{icon}</span>}{children}</>;
  if (download || external || href.startsWith("http")) {
    return <a href={href} className={cls} download={download} target={external ? "_blank" : undefined} rel="noreferrer">{inner}</a>;
  }
  return <Link href={href} className={cls}>{inner}</Link>;
}

export function Toggle({ checked, onChange, label, description, icon }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; description?: string; icon?: string;
}) {
  return (
    <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
      className={`group flex items-start gap-3 text-left p-3.5 rounded-lg border transition-all duration-200 w-full ${
        checked ? "bg-white border-[var(--color-primary)]/50 shadow-[0_8px_24px_-14px_rgba(212,175,55,0.9)]" : "bg-white/50 border-[var(--color-outline-variant)]/50 hover:bg-white/80"}`}>
      {icon && (
        <span className={`material-symbols-outlined text-[20px] mt-0.5 transition-colors ${checked ? "text-[var(--color-primary)] icon-fill" : "text-[var(--color-outline)]"}`}>{icon}</span>
      )}
      <span className="flex-1 min-w-0">
        <span className="block text-[13px] font-semibold text-[var(--color-on-background)]">{label}</span>
        {description && <span className="block text-[12px] text-[var(--color-on-surface-variant)] mt-0.5 leading-snug">{description}</span>}
      </span>
      <span className={`relative w-9 h-5 rounded-full shrink-0 mt-0.5 transition-colors ${checked ? "bg-[var(--color-primary)]" : "bg-[var(--color-outline-variant)]"}`}>
        <motion.span layout transition={{ type: "spring", stiffness: 500, damping: 32 }}
          className={`absolute top-0.5 w-4 h-4 rounded-full bg-white shadow ${checked ? "right-0.5" : "left-0.5"}`} />
      </span>
    </button>
  );
}

export function Segmented<T extends string>({ value, onChange, options, layoutId }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string; hint?: string }[]; layoutId: string;
}) {
  return (
    <div className="inline-flex max-w-full overflow-x-auto p-1 rounded-lg bg-black/[0.045] border border-black/[0.04]">
      {options.map((o) => (
        <button key={o.value} type="button" onClick={() => onChange(o.value)} title={o.hint}
          className={`relative px-3.5 h-8 rounded-lg text-[12px] font-semibold whitespace-nowrap transition-colors ${value === o.value ? "text-[var(--color-on-background)]" : "text-[var(--color-on-surface-variant)] hover:text-[var(--color-on-background)]"}`}>
          {value === o.value && (
            <motion.span layoutId={layoutId} transition={{ type: "spring", stiffness: 400, damping: 34 }}
              className="absolute inset-0 rounded-md bg-white shadow-[0_2px_8px_-2px_rgba(0,0,0,0.15)]" />
          )}
          <span className="relative">{o.label}</span>
        </button>
      ))}
    </div>
  );
}

/* ───────────────────────────── status + numbers ───────────────────────────── */

const STATUS_STYLES: Record<string, { dot: string; bg: string; text: string; label: string }> = {
  completed: { dot: "bg-[#0aac23]", bg: "bg-[#0aac23]/10", text: "text-[#13692a]", label: "Completed" },
  running: { dot: "bg-[var(--color-primary)] animate-pulse", bg: "bg-[var(--color-primary)]/12", text: "text-[#7a5f10]", label: "Running" },
  queued: { dot: "bg-[var(--color-outline)] animate-pulse", bg: "bg-black/5", text: "text-[var(--color-on-surface-variant)]", label: "Queued" },
  failed: { dot: "bg-[#dc3c3d]", bg: "bg-[#dc3c3d]/10", text: "text-[#9b2525]", label: "Failed" },
  cancelled: { dot: "bg-[var(--color-outline)]", bg: "bg-black/5", text: "text-[var(--color-on-surface-variant)]", label: "Cancelled" },
};

export function StatusPill({ status }: { status: string }) {
  const s = STATUS_STYLES[status] ?? STATUS_STYLES.queued;
  return (
    <span className={`inline-flex items-center gap-1.5 h-6 px-2.5 rounded-md text-[11px] font-semibold ${s.bg} ${s.text}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${s.dot}`} />{s.label}
    </span>
  );
}

export function Stat({ label, value, sub, accent, icon }: { label: string; value: ReactNode; sub?: ReactNode; accent?: boolean; icon?: string }) {
  return (
    <div className={`${panelClass} !rounded-xl p-5 overflow-hidden`}>
      {accent && <div className="absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r from-[#f3e2a6] via-[#d4af37] to-[#f3e2a6]" />}
      <div className="flex items-center justify-between">
        <Eyebrow>{label}</Eyebrow>
        {icon && <span className="material-symbols-outlined text-[18px] text-[var(--color-outline)]">{icon}</span>}
      </div>
      <div className="text-[28px] font-semibold tracking-[-0.02em] text-[var(--color-on-background)] mt-2 tabular-nums truncate">{value}</div>
      {sub && <div className="text-[12px] text-[var(--color-on-surface-variant)] mt-1 leading-snug">{sub}</div>}
    </div>
  );
}

export function EmptyState({ icon, title, body, action }: { icon: string; title: string; body?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-16 px-6 rounded-xl border-2 border-dashed border-[var(--color-outline-variant)]/60 bg-white/30">
      <div className="w-14 h-14 rounded-lg bg-white shadow-sm flex items-center justify-center mb-4">
        <span className="material-symbols-outlined text-[28px] text-[var(--color-primary)]">{icon}</span>
      </div>
      <div className="text-[16px] font-semibold text-[var(--color-on-background)]">{title}</div>
      {body && <div className="text-[13px] text-[var(--color-on-surface-variant)] mt-1.5 max-w-md leading-relaxed">{body}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-lg bg-gradient-to-r from-black/[0.04] via-black/[0.07] to-black/[0.04] ${className}`} />;
}

/** Destructive action that asks for a second click instead of a browser confirm() dialog. */
export function ConfirmButton({ onConfirm, label = "Delete", icon = "delete" }: { onConfirm: () => void; label?: string; icon?: string }) {
  const [armed, setArmed] = useState(false);
  const t = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (t.current) clearTimeout(t.current); }, []);
  return (
    <button type="button" title={label}
      onClick={(e) => {
        e.stopPropagation();
        if (armed) { onConfirm(); setArmed(false); return; }
        setArmed(true);
        t.current = setTimeout(() => setArmed(false), 3000);
      }}
      className={`inline-flex items-center gap-1 h-8 rounded-lg transition-all duration-200 text-[12px] font-semibold ${
        armed ? "px-3 bg-[#c94b4b] text-white" : "w-8 justify-center text-[var(--color-outline)] hover:text-[#c94b4b] hover:bg-[#c94b4b]/10"}`}>
      <span className="material-symbols-outlined text-[17px]">{icon}</span>
      {armed && "Confirm"}
    </button>
  );
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <Button size="sm" variant="ghost" icon={done ? "check" : "content_copy"}
      onClick={async () => { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500); }}>
      {done ? "Copied" : label}
    </Button>
  );
}

/* ───────────────────────────── toasts ───────────────────────────── */

type Toast = { id: number; tone: "info" | "success" | "error"; title: string; body?: string };
const ToastCtx = createContext<(t: Omit<Toast, "id">) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const push = useCallback((t: Omit<Toast, "id">) => {
    const id = Date.now() + Math.random();
    setToasts((s) => [...s, { ...t, id }]);
    setTimeout(() => setToasts((s) => s.filter((x) => x.id !== id)), 4500);
  }, []);
  const icon = { info: "info", success: "check_circle", error: "error" };
  const color = { info: "text-[var(--color-primary)]", success: "text-[#0aac23]", error: "text-[#dc3c3d]" };
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed top-6 right-6 z-[200] flex flex-col gap-2 w-[340px] pointer-events-none">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div key={t.id} layout initial={{ opacity: 0, x: 40, scale: 0.96 }} animate={{ opacity: 1, x: 0, scale: 1 }}
              exit={{ opacity: 0, x: 40, scale: 0.96 }} transition={{ type: "spring", stiffness: 400, damping: 30 }}
              className="pointer-events-auto flex gap-3 items-start p-4 rounded-lg bg-[var(--color-inverse-surface)]/95 text-white backdrop-blur-xl shadow-2xl border border-white/10">
              <span className={`material-symbols-outlined icon-fill text-[20px] ${color[t.tone]}`}>{icon[t.tone]}</span>
              <div className="min-w-0">
                <div className="text-[13px] font-semibold">{t.title}</div>
                {t.body && <div className="text-[12px] text-white/70 mt-0.5 leading-snug">{t.body}</div>}
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </ToastCtx.Provider>
  );
}

/* ───────────────────────────── helpers ───────────────────────────── */

export function relativeTime(iso: string): string {
  const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
  const s = Math.round((Date.now() - d.getTime()) / 1000);
  if (Number.isNaN(s)) return "";
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function duration(s?: number | null): string {
  if (s == null) return "-";
  if (s < 60) return `${Math.round(s)}s`;
  return `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;
}

/** Open a past run in the dashboard. */
export function openRun(sessionId: string) {
  localStorage.setItem("neuralflow_sessionId", sessionId);
  localStorage.removeItem("neuralflow_currentPhase");
  window.location.href = "/";
}

/** Close an overlay with the Escape key. */
export function useEscape(onEscape: () => void, active = true) {
  useEffect(() => {
    if (!active) return;
    const h = (e: KeyboardEvent) => { if (e.key === "Escape") onEscape(); };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [onEscape, active]);
}
