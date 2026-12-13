"use client";

import { API_BASE_URL } from "@/config";
import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useState } from "react";
import { useEscape, useToast } from "../ui";

type PreviewRow = Record<string, string | number | boolean | null>;
type Preview = { columns: string[]; rows: PreviewRow[] };

/** First rows of a session's dataset in a modal. Returns an opener and the modal element to render. */
export function useDataPreview() {
  const toast = useToast();
  const [preview, setPreview] = useState<Preview | null>(null);
  const close = useCallback(() => setPreview(null), []);
  useEscape(close, !!preview);

  const open = async (sessionId: string) => {
    const res = await fetch(`${API_BASE_URL}/api/v1/dataset/preview/${sessionId}?rows=25`).catch(() => null);
    if (res?.ok) setPreview(await res.json());
    else toast({ tone: "error", title: "Preview unavailable", body: "The dataset for this run is not on disk." });
  };

  const modal = (
    <AnimatePresence>
      {preview && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={close}
          className="fixed inset-0 z-[100] flex items-center justify-center p-4 md:p-8 bg-[#121110]/45 backdrop-blur-md">
          <motion.div initial={{ scale: 0.97, y: 12 }} animate={{ scale: 1, y: 0 }} exit={{ scale: 0.97, y: 12 }} onClick={(e) => e.stopPropagation()}
            transition={{ type: "spring", stiffness: 320, damping: 30 }}
            className="bg-white rounded-xl shadow-2xl w-full max-w-6xl max-h-[85vh] flex flex-col overflow-hidden">
            <div className="flex items-center justify-between px-6 py-4 border-b border-black/[0.06]">
              <div className="flex items-center gap-3">
                <span className="material-symbols-outlined text-[var(--color-primary)]">table_view</span>
                <div>
                  <div className="text-[15px] font-semibold">Dataset preview</div>
                  <div className="text-[12px] text-[var(--color-outline)]">First {preview.rows.length} rows · {preview.columns.length} columns</div>
                </div>
              </div>
              <button onClick={close} className="w-9 h-9 rounded-lg hover:bg-black/5 flex items-center justify-center" aria-label="Close preview">
                <span className="material-symbols-outlined">close</span>
              </button>
            </div>
            <div className="flex-1 overflow-auto custom-scrollbar">
              <table className="w-full text-[13px]">
                <thead className="sticky top-0 bg-[#faf9f7] z-10">
                  <tr>
                    <th className="px-4 py-2.5 text-left text-[11px] text-[var(--color-outline)] font-semibold w-10">#</th>
                    {preview.columns.map((c) => <th key={c} className="px-4 py-2.5 text-left text-[11px] uppercase tracking-[0.08em] text-[var(--color-on-surface-variant)] font-semibold whitespace-nowrap">{c}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {preview.rows.map((row, i) => (
                    <tr key={i} className="border-t border-black/[0.04] hover:bg-[var(--color-primary)]/[0.05]">
                      <td className="px-4 py-2 text-[var(--color-outline)] tabular-nums">{i + 1}</td>
                      {preview.columns.map((c) => (
                        <td key={c} className={`px-4 py-2 whitespace-nowrap max-w-[240px] truncate ${typeof row[c] === "number" ? "tabular-nums text-right" : ""}`} title={String(row[c])}>
                          {row[c] === null ? <span className="text-[var(--color-outline)] italic text-[12px]">null</span> : String(row[c])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );

  return { open, modal };
}
