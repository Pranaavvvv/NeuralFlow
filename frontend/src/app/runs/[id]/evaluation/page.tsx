"use client";

import RequireCompleted from "@/components/run/RequireCompleted";
import { EvaluationSection } from "@/components/run/sections";

export default function Page() {
  return <RequireCompleted>{(sid) => <EvaluationSection sessionId={sid} />}</RequireCompleted>;
}
