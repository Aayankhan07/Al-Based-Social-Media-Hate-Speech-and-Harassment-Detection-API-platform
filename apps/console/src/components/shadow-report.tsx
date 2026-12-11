"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ApiProblem, apiFetch } from "@/lib/api";
import { gates, pct } from "@/lib/models";
import { LABELS } from "@/lib/review";
import type { ShadowReport } from "@/lib/types";

export function ShadowReportView({ token, version }: { token: string; version: string }) {
  const [report, setReport] = useState<ShadowReport | null>(null);
  useEffect(() => {
    let alive = true;
    apiFetch<ShadowReport>(`/v1/models/${encodeURIComponent(version)}/shadow-report`, {}, token)
      .then((r) => alive && setReport(r))
      .catch((err) =>
        toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err)),
      );
    return () => {
      alive = false;
    };
  }, [token, version]);

  if (!report) return <p className="text-sm text-muted-foreground">Loading…</p>;
  const g = gates(report);
  const ms = (v: number | null) => (v === null ? "—" : `${v} ms`);
  return (
    <div className="space-y-6">
      <div>
        <Link href="/admin/models" className="text-sm underline">
          ← Model versions
        </Link>
        <h1 className="mt-2 font-mono text-lg font-semibold">{report.version}</h1>
        <p className="text-sm text-muted-foreground">
          {report.detector} · {report.status}
        </p>
      </div>
      <ul className="space-y-1 text-sm" data-testid="shadow-gates">
        <li>
          {g.predictions ? "✓" : "✗"} {report.n_predictions} shadow predictions (need{" "}
          {report.min_predictions})
        </li>
        <li>
          {g.agreement ? "✓" : "✗"} agreement with the live label {pct(report.agreement)} (need{" "}
          {pct(report.min_agreement)}, or an override note)
        </li>
        <li>
          Reviewed items in the window: {report.review.n} · shadow accuracy{" "}
          {pct(report.review.shadow_accuracy)} · live accuracy {pct(report.review.active_accuracy)}
        </li>
      </ul>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Label</TableHead>
            <TableHead>Live share</TableHead>
            <TableHead>Shadow share</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {LABELS.map((l) => (
            <TableRow key={l}>
              <TableCell>{l}</TableCell>
              <TableCell>{pct(report.label_distribution.active[l] ?? 0)}</TableCell>
              <TableCell>{pct(report.label_distribution.shadow[l] ?? 0)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-sm text-muted-foreground">
        Latency: shadow model p50 {ms(report.latency_ms.shadow_model_p50)}, p95{" "}
        {ms(report.latency_ms.shadow_model_p95)}; whole live request p50{" "}
        {ms(report.latency_ms.active_request_p50)}, p95 {ms(report.latency_ms.active_request_p95)}.
      </p>
    </div>
  );
}
