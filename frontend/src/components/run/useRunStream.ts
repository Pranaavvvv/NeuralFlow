"use client";

import { WS_BASE_URL } from "@/config";
import { useEffect, useState } from "react";

export const PHASES = ["Queued", "Ingestion", "Profiling", "Engineering", "Training", "Tuning", "Evaluation", "Reporting", "Completed"];
export const TERMINAL = ["Completed", "Failed", "Cancelled"];

export type LogKind = "phase" | "event" | "log" | "agent" | "model" | "warn" | "error";
export interface LogLine { id: number; time: string; kind: LogKind; node?: string; status?: string; msg: string }
export interface ModelRow {
  model_name: string; score: number | null; cv_std: number | null; fit_seconds: number; status: string;
  metric?: string; error?: string; index?: number; total?: number;
}
export interface FeatureDecisionLive { name: string; expression: string; status: string; gain: number | null }

export interface RunStream {
  phase: string;
  lastActive: string;
  phaseTimes: Record<string, number>;
  startedAt: number | null;
  endedAt: number | null;
  logs: LogLine[];
  models: ModelRow[];
  features: FeatureDecisionLive[];
  connected: boolean;
}

const EMPTY: RunStream = {
  phase: "Idle", lastActive: "Queued", phaseTimes: {}, startedAt: null, endedAt: null, logs: [], models: [], features: [], connected: false,
};

function classify(msg: string): LogKind {
  if (/failed|error|traceback/i.test(msg)) return "error";
  if (/^WARNING|imbalanced|dropped '/i.test(msg)) return "warn";
  if (/^(Feature agent|\s+[+\-x] )/.test(msg)) return "agent";
  if (/(=|±).*\(\d+(\.\d+)?s\)$|trials|ensemble|threshold|Holdout/i.test(msg)) return "model";
  return "log";
}

/** Subscribes to the run's WebSocket (which replays history first, then tails) and folds events into UI state. */
export function useRunStream(sessionId: string | null): RunStream {
  const [state, setState] = useState<RunStream>(EMPTY);

  useEffect(() => {
    if (!sessionId) return;
    let n = 0;
    let closedByUs = false;
    const ws = new WebSocket(`${WS_BASE_URL}/api/v1/stream/${sessionId}`);
    ws.onopen = () => setState({ ...EMPTY, connected: true });
    ws.onclose = () => { if (!closedByUs) setState((s) => ({ ...s, connected: false })); };
    ws.onmessage = (event) => {
      let data: Record<string, unknown>;
      try { data = JSON.parse(event.data); } catch { return; }
      const ts = data.timestamp ? new Date(String(data.timestamp)).getTime() : Date.now();
      const time = new Date(ts).toLocaleTimeString("en-GB", { hour12: false });
      setState((s) => {
        const next = { ...s, startedAt: s.startedAt ?? ts };
        if (data.type === "phase") {
          const p = String(data.content);
          next.phase = p;
          if (!TERMINAL.includes(p)) next.lastActive = p;
          if (!(p in s.phaseTimes)) next.phaseTimes = { ...s.phaseTimes, [p]: ts };
          if (TERMINAL.includes(p)) next.endedAt = ts;
          next.logs = [...s.logs, { id: n++, time, kind: "phase", msg: p }];
        } else if (data.type === "node_event") {
          const status = String(data.status);
          next.logs = [...s.logs, { id: n++, time, kind: status === "FAILED" ? "error" : "event", node: String(data.node), status, msg: String(data.message) }];
        } else if (data.type === "token") {
          const msg = String(data.content).replace(/\n$/, "");
          next.logs = [...s.logs, { id: n++, time, kind: classify(msg), msg }];
        } else if (data.type === "metric") {
          const payload = data.payload as Record<string, unknown>;
          if (data.name === "model_scored" || data.name === "leaderboard_row") {
            const row = payload as unknown as ModelRow;
            next.models = [...s.models.filter((m) => m.model_name !== row.model_name), row];
          } else if (data.name === "feature_decision") {
            next.features = [...s.features, payload as unknown as FeatureDecisionLive];
          }
        }
        return next;
      });
    };
    return () => { closedByUs = true; ws.close(); };
  }, [sessionId]);

  return sessionId ? state : EMPTY;
}
