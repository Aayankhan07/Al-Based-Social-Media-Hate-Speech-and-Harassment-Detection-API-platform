"use client";

import { useEffect, useState } from "react";
import { ModelCard } from "@/components/evaluation-tables";
import { ApiProblem, apiFetch } from "@/lib/api";
import type { ActiveModels } from "@/lib/evaluation";

export default function EvaluationPage() {
  const [data, setData] = useState<ActiveModels | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<ActiveModels>("/v1/models/active")
      .then((d) => setData({ models: Array.isArray(d?.models) ? d.models : [] }))
      .catch((e) =>
        setError(
          e instanceof ApiProblem
            ? `${e.problem.title}: ${e.problem.detail}`
            : "the API is unreachable",
        ),
      );
  }, []);

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-xl font-semibold">Evaluation</h1>
        <p className="max-w-2xl text-sm text-muted-foreground">
          The public model card of the versions serving requests now. Every number comes from the
          evaluation scripts run on pinned test data; values not measured yet say pending. Decisions
          are advisory: keep a human in the loop.
        </p>
      </header>
      {error && <p role="alert">Could not load the model card: {error}</p>}
      {!data && !error && <p className="text-sm text-muted-foreground">Loading…</p>}
      {data && data.models.length === 0 && <p>No active model version is published yet.</p>}
      {data?.models.map((m) => (
        <ModelCard key={m.detector} model={m} />
      ))}
    </div>
  );
}
