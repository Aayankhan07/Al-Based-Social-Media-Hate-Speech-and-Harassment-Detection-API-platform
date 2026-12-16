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
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem, apiFetch } from "@/lib/api";
import { parseWords, STRICTNESS, wordsToText } from "@/lib/key-settings";
import type { KeyOut, Strictness } from "@/lib/types";

export function KeySettingsDialog({
  apiKey,
  token,
  onSaved,
}: {
  apiKey: KeyOut;
  token: string;
  onSaved: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [strictness, setStrictness] = useState<Strictness>("medium");
  const [block, setBlock] = useState("");
  const [allow, setAllow] = useState("");
  const [busy, setBusy] = useState(false);

  function change(next: boolean) {
    if (next) {
      // Start from the saved values each time, so a cancelled edit is dropped.
      setStrictness(apiKey.strictness ?? "medium");
      setBlock(wordsToText(apiKey.block_words ?? []));
      setAllow(wordsToText(apiKey.allow_words ?? []));
    }
    setOpen(next);
  }

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      await apiFetch<KeyOut>(
        `/v1/keys/${apiKey.id}`,
        {
          method: "PATCH",
          body: JSON.stringify({
            strictness,
            block_words: parseWords(block),
            allow_words: parseWords(allow),
          }),
        },
        token,
      );
      toast.success("Rules saved");
      setOpen(false);
      onSaved();
    } catch (err) {
      toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button variant="ghost" size="sm" onClick={() => change(true)}>
        Rules
      </Button>
      <Dialog open={open} onOpenChange={change}>
        <DialogContent>
          <form onSubmit={save} className="space-y-4">
            <DialogHeader>
              <DialogTitle>Rules for {apiKey.name}</DialogTitle>
              <DialogDescription>They apply to every request made with this key.</DialogDescription>
            </DialogHeader>
            <div className="space-y-2">
              <Label htmlFor="strictness">Strictness</Label>
              <select
                id="strictness"
                className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                value={strictness}
                onChange={(e) => setStrictness(e.target.value as Strictness)}
              >
                {STRICTNESS.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
              <p className="text-xs text-muted-foreground">
                {STRICTNESS.find((s) => s.value === strictness)?.hint}
              </p>
            </div>
            <div className="space-y-2">
              <Label htmlFor="block-words">Always flag these words</Label>
              <Textarea
                id="block-words"
                rows={4}
                dir="auto"
                value={block}
                onChange={(e) => setBlock(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">One word or phrase per line, up to 200.</p>
            </div>
            <div className="space-y-2">
              <Label htmlFor="allow-words">Do not flag because of these words</Label>
              <Textarea
                id="allow-words"
                rows={4}
                dir="auto"
                value={allow}
                onChange={(e) => setAllow(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Text only. The rest of the text is still checked, and threats are always flagged.
              </p>
            </div>
            <DialogFooter>
              <Button type="submit" disabled={busy}>
                {busy ? "Saving…" : "Save"}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  );
}
