"use client";

import type { ReactNode } from "react";
import { EmptyState, LinkButton } from "../ui";
import { useRun } from "./RunContext";

/** Results pages only make sense for a finished run; otherwise point back to the live pipeline. */
export default function RequireCompleted({ children }: { children: (sessionId: string) => ReactNode }) {
  const { sessionId, completed, running, status } = useRun();
  if (completed) return <>{children(sessionId)}</>;
  return (
    <EmptyState icon={running ? "hourglass_top" : "block"}
      title={running ? "Still training" : `This run ${status === "failed" ? "failed" : "was cancelled"}`}
      body={running ? "This page fills in as soon as the run completes. Follow it live in the meantime." : "There are no results to show. The pipeline log explains what happened."}
      action={<LinkButton href={`/runs/${sessionId}`} variant="primary" icon={running ? "sensors" : "timeline"}>{running ? "Watch it live" : "Open the pipeline log"}</LinkButton>} />
  );
}
