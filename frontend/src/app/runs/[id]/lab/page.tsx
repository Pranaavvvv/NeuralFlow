"use client";

import RequireCompleted from "@/components/run/RequireCompleted";
import { LabSection } from "@/components/run/sections";

export default function Page() {
  return <RequireCompleted>{(sid) => <LabSection sessionId={sid} />}</RequireCompleted>;
}
