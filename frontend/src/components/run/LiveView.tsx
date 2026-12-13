"use client";

import { motion } from "framer-motion";
import LiveConsole from "./LiveConsole";
import PipelineTracker from "./PipelineTracker";
import { useRun } from "./RunContext";

/** Pipeline tracker + live telemetry console for the current run. */
export default function LiveView() {
  const { run, running, completed, status, experiment } = useRun();
  return (
    <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }} className="flex flex-col gap-5 pb-16">
      {status === "failed" && experiment?.error && (
        <div className="rounded-xl border border-[#dc3c3d]/25 bg-[#dc3c3d]/[0.06] px-5 py-4 flex gap-3 text-[13px]">
          <span className="material-symbols-outlined text-[#dc3c3d]">error</span>
          <div>
            <div className="font-semibold text-[#9b2525]">The run failed</div>
            <div className="text-[var(--color-on-surface-variant)] mt-0.5 font-mono text-[12px] whitespace-pre-wrap">{experiment.error}</div>
          </div>
        </div>
      )}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:h-[calc(100vh-260px)] lg:min-h-[560px]">
        <div className="lg:col-span-4 xl:col-span-3 min-h-0"><PipelineTracker run={run} completedFromDb={completed} /></div>
        <div className="lg:col-span-8 xl:col-span-9 min-h-0"><LiveConsole run={run} running={running} /></div>
      </div>
    </motion.div>
  );
}
