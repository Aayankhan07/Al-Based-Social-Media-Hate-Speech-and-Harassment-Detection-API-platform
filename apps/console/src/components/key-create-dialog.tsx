"use client";

import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProblem, apiFetch } from "@/lib/api";
import type { KeyCreated } from "@/lib/types";

export function KeyCreateDialog({ token, onCreated }: { token: string; onCreated: () => void }) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [environment, setEnvironment] = useState<"test" | "live">("test");
  const [created, setCreated] = useState<KeyCreated | null>(null);
  const [busy, setBusy] = useState(false);

  function close(next: boolean) {
    setOpen(next);
    if (!next) {
      setCreated(null);
      setName("");
    }
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      const k = await apiFetch<KeyCreated>(
        "/v1/keys",
        { method: "POST", body: JSON.stringify({ name, environment }) },
        token,
      );
      setCreated(k);
      onCreated();
    } catch (err) {
      toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button onClick={() => setOpen(true)}>Create key</Button>
      <Dialog open={open} onOpenChange={close}>
        <DialogContent>
          {created ? (
            <>
              <DialogHeader>
                <DialogTitle>Copy your key now</DialogTitle>
                <DialogDescription>
                  This is the only time the full key is shown. Store it in a secret manager.
                </DialogDescription>
              </DialogHeader>
              <code data-testid="new-key" className="block break-all rounded-md bg-muted p-3 text-sm">
                {created.key}
              </code>
              <DialogFooter>
                <Button
                  variant="outline"
                  onClick={() => {
                    navigator.clipboard.writeText(created.key);
                    toast.success("Key copied");
                  }}
                >
                  Copy
                </Button>
                <Button onClick={() => close(false)}>Done</Button>
              </DialogFooter>
            </>
          ) : (
            <form onSubmit={submit} className="space-y-4">
              <DialogHeader>
                <DialogTitle>Create API key</DialogTitle>
              </DialogHeader>
              <div className="space-y-2">
                <Label htmlFor="key-name">Name</Label>
                <Input
                  id="key-name"
                  required
                  maxLength={60}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="key-env">Environment</Label>
                <select
                  id="key-env"
                  className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  value={environment}
                  onChange={(e) => setEnvironment(e.target.value as "test" | "live")}
                >
                  <option value="test">test</option>
                  <option value="live">live</option>
                </select>
              </div>
              <DialogFooter>
                <Button type="submit" disabled={busy}>
                  {busy ? "Creating…" : "Create"}
                </Button>
              </DialogFooter>
            </form>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
