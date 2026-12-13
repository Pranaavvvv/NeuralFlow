"use client";

import RequireCompleted from "@/components/run/RequireCompleted";
import { MonitorSection } from "@/components/run/sections";

export default function Page() {
  return <RequireCompleted>{(sid) => <MonitorSection sessionId={sid} />}</RequireCompleted>;
}
