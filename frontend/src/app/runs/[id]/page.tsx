"use client";

import LiveView from "@/components/run/LiveView";
import { useRun } from "@/components/run/RunContext";
import { OverviewSection } from "@/components/run/sections";

/** While a run is in progress (or if it halted) this is the live pipeline; once it completes, the overview. */
export default function RunPage() {
  const { completed, sessionId } = useRun();
  return completed ? <OverviewSection sessionId={sessionId} /> : <LiveView />;
}
