"use client";

import RequireCompleted from "@/components/run/RequireCompleted";
import { ModelsSection } from "@/components/run/sections";

export default function Page() {
  return <RequireCompleted>{(sid) => <ModelsSection sessionId={sid} />}</RequireCompleted>;
}
