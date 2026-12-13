"use client";

import { createContext, useContext } from "react";
import type { RunStream } from "./useRunStream";

export interface ExperimentRow {
  id: string; status: string; objective: string; error?: string | null; duration_s?: number | null; created_at: string;
  task_type?: string | null;
}

export interface RunState {
  sessionId: string;
  run: RunStream;
  experiment: ExperimentRow | null | undefined;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  running: boolean;
  completed: boolean;
}

export const RunCtx = createContext<RunState | null>(null);

export function useRun(): RunState {
  const ctx = useContext(RunCtx);
  if (!ctx) throw new Error("useRun must be used inside the /runs/[id] layout");
  return ctx;
}
