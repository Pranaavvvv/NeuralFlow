"use client";

import { API_BASE_URL } from "@/config";
import { useRouter } from "next/navigation";
import { useDataPreview } from "@/components/run/DataPreview";
import Launcher, { type Dataset, type RunOptions } from "@/components/run/Launcher";
import { useToast } from "@/components/ui";

/** Landing page: describe a goal, attach data, pick options. A launched run lives at /runs/{id}. */
export default function HomePage() {
  const router = useRouter();
  const toast = useToast();
  const preview = useDataPreview();

  const launch = async ({ goal, metric, target, dataset, options }: { goal: string; metric: string; target: string; dataset: Dataset | null; options: RunOptions }) => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/orchestrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: goal, target_metric: metric || undefined, target_column: target || undefined, session_id: dataset?.sessionId, options }),
      });
      const data = await res.json();
      if (!res.ok) {
        const detail = typeof data.detail === "string" ? data.detail : data.detail?.[0]?.msg ?? JSON.stringify(data.detail);
        toast({ tone: "error", title: "Run not started", body: detail });
        return;
      }
      router.push(`/runs/${data.session_id}`);
    } catch {
      toast({ tone: "error", title: "API unreachable", body: `Could not reach ${API_BASE_URL}` });
    }
  };

  return (
    <div className="flex flex-col h-full gap-4 md:gap-6 min-h-0 relative">
      <Launcher onLaunch={launch} onPreview={preview.open} />
      {preview.modal}
    </div>
  );
}
