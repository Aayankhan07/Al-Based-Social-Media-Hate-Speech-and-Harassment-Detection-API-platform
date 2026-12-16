"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { KeyCreateDialog } from "@/components/key-create-dialog";
import { KeySettingsDialog } from "@/components/key-settings-dialog";
import { RequireSession } from "@/components/require-session";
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
import type { KeyOut } from "@/lib/types";

function KeysTable({ token }: { token: string }) {
  const [keys, setKeys] = useState<KeyOut[] | null>(null);
  const [version, setVersion] = useState(0);
  const load = () => setVersion((v) => v + 1);

  useEffect(() => {
    let alive = true;
    apiFetch<KeyOut[]>("/v1/keys", {}, token)
      .then((k) => alive && setKeys(k))
      .catch((err) => toast.error(err instanceof ApiProblem ? err.message : String(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  async function revoke(k: KeyOut) {
    if (!window.confirm(`Revoke ${k.name} (${k.prefix}…)? Apps using it stop working.`)) return;
    await apiFetch(`/v1/keys/${k.id}`, { method: "DELETE" }, token);
    load();
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">API keys</h1>
        <KeyCreateDialog token={token} onCreated={load} />
      </div>
      {keys === null ? (
        <p className="text-sm text-muted-foreground">Loading…</p>
      ) : keys.length === 0 ? (
        <p className="text-sm text-muted-foreground">No keys yet. Create one to call the API.</p>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Name</TableHead>
              <TableHead>Key</TableHead>
              <TableHead>Environment</TableHead>
              <TableHead>Created</TableHead>
              <TableHead>Status</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {keys.map((k) => (
              <TableRow key={k.id}>
                <TableCell>{k.name}</TableCell>
                <TableCell className="font-mono text-xs">{k.prefix}…</TableCell>
                <TableCell>{k.environment}</TableCell>
                <TableCell>{k.created_at.slice(0, 10)}</TableCell>
                <TableCell>
                  {k.revoked_at ? (
                    <Badge variant="destructive">revoked</Badge>
                  ) : (
                    <Badge variant="secondary">active</Badge>
                  )}
                </TableCell>
                <TableCell className="text-right">
                  {!k.revoked_at && (
                    <>
                      {/* An API from before rules per key sends no strictness. */}
                      {k.strictness && (
                        <KeySettingsDialog apiKey={k} token={token} onSaved={load} />
                      )}
                      <Button variant="ghost" size="sm" onClick={() => revoke(k)}>
                        Revoke
                      </Button>
                    </>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}

export default function KeysPage() {
  return <RequireSession>{(token) => <KeysTable token={token} />}</RequireSession>;
}
