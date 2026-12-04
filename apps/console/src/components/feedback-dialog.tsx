"use client";

import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem, apiFetch } from "@/lib/api";

const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;

export function FeedbackDialog({ requestId, apiKey }: { requestId: string; apiKey: string }) {
  const [open, setOpen] = useState(false);
  const [label, setLabel] = useState<(typeof LABELS)[number]>("neutral");
  const [note, setNote] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    try {
      await apiFetch(
        "/v1/feedback",
        {
          method: "POST",
          body: JSON.stringify({ request_id: requestId, correct_label: label, note: note || null }),
        },
        apiKey,
      );
      toast.success("Thanks, sent for review");
      setOpen(false);
    } catch (err) {
      toast.error(err instanceof ApiProblem ? err.problem.detail || err.message : String(err));
    }
  }

  return (
    <>
      <Button variant="outline" size="sm" onClick={() => setOpen(true)}>
        Report wrong label
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent>
          <form onSubmit={submit} className="space-y-4">
            <DialogHeader>
              <DialogTitle>Report wrong label</DialogTitle>
            </DialogHeader>
            <div className="space-y-2">
              <Label htmlFor="fb-label">Correct label</Label>
              <select
                id="fb-label"
                className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                value={label}
                onChange={(e) => setLabel(e.target.value as (typeof LABELS)[number])}
              >
                {LABELS.map((l) => (
                  <option key={l}>{l}</option>
                ))}
              </select>
            </div>
            <div className="space-y-2">
              <Label htmlFor="fb-note">Note (optional)</Label>
              <Textarea id="fb-note" maxLength={500} value={note} onChange={(e) => setNote(e.target.value)} />
            </div>
            <DialogFooter>
              <Button type="submit">Send</Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  );
}
