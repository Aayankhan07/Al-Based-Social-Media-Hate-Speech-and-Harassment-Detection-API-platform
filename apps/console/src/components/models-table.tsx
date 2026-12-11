"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ApiProblem, apiFetch } from "@/lib/api";
import { type Transition, needsOverrideOnly, transitions } from "@/lib/models";
import type { ModelVersion } from "@/lib/types";

const STATUS_VARIANT = {
  active: "default",
  shadow: "secondary",
  candidate: "outline",
  retired: "outline",
} as const;

export function ModelsTable({ token }: { token: string }) {
  const [models, setModels] = useState<ModelVersion[] | null>(null);
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let alive = true;
    apiFetch<ModelVersion[]>("/v1/models", {}, token)
      .then((m) => alive && setModels(m))
      .catch((err) => toast.error(err instanceof ApiProblem ? err.message : String(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  async function promote(mv: ModelVersion, t: Transition, note?: string) {
    if (!note && !window.confirm(`Move ${mv.version} from ${mv.status} to ${t.to}?`)) return;
    try {
      await apiFetch(
        `/v1/models/${encodeURIComponent(mv.version)}/promote`,
        { method: "POST", body: JSON.stringify({ to: t.to, note: note ?? null }) },
        token,
      );
      toast.success(`${mv.version} is now ${t.to}`);
      setVersion((v) => v + 1);
    } catch (err) {
      if (err instanceof ApiProblem && err.problem.status === 409) {
        const reasons = err.problem.reasons ?? [err.problem.detail];
        if (!note && needsOverrideOnly(reasons)) {
          const given = window.prompt(`${reasons[0]}\n\nOverride note (written to the audit log):`);
          if (given?.trim()) await promote(mv, t, given.trim());
          return;
        }
        toast.error(reasons.join("\n"));
      } else {
        toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err));
      }
    }
  }

  if (models === null) return <p className="text-sm text-muted-foreground">Loading…</p>;
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Model versions</h1>
      {models.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          No versions registered. Run{" "}
          <code className="font-mono">python -m moderation_ml.export.register</code>.
        </p>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Version</TableHead>
              <TableHead>Detector</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Registered</TableHead>
              <TableHead>Activated</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {models.map((mv) => {
              const hasActive = models.some(
                (m) => m.detector === mv.detector && m.status === "active",
              );
              return (
                <TableRow key={mv.id}>
                  <TableCell className="font-mono text-xs">
                    <Link
                      href={`/admin/models/${encodeURIComponent(mv.version)}`}
                      className="underline"
                    >
                      {mv.version}
                    </Link>
                  </TableCell>
                  <TableCell>{mv.detector}</TableCell>
                  <TableCell>
                    <Badge data-testid={`status-${mv.version}`} variant={STATUS_VARIANT[mv.status]}>
                      {mv.status}
                    </Badge>
                  </TableCell>
                  <TableCell>{mv.created_at?.slice(0, 10) ?? "—"}</TableCell>
                  <TableCell>{mv.activated_at?.slice(0, 10) ?? "—"}</TableCell>
                  <TableCell className="space-x-1 text-right">
                    {transitions(mv, hasActive).map((t) => (
                      <Button key={t.to} size="sm" variant="outline" onClick={() => promote(mv, t)}>
                        {t.label}
                      </Button>
                    ))}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
