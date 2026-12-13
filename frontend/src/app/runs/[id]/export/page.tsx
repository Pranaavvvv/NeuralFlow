"use client";

import RequireCompleted from "@/components/run/RequireCompleted";
import { ExportSection } from "@/components/run/sections";

export default function Page() {
  return <RequireCompleted>{(sid) => <ExportSection sessionId={sid} />}</RequireCompleted>;
}
