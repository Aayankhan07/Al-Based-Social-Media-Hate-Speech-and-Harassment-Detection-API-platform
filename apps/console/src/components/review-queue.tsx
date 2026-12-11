"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { HighlightedText } from "@/components/highlighted-text";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem, apiFetch } from "@/lib/api";
import {
  type DecisionBody,
  LABELS,
  TARGET_GROUPS,
  decisionBody,
  formatKappa,
  retrainProgress,
} from "@/lib/review";
import type { ReviewAction, ReviewItem, ReviewStats } from "@/lib/types";

type Loaded = { items: ReviewItem[]; stats: ReviewStats };

function errorText(err: unknown): string {
  return err instanceof ApiProblem ? err.problem.detail || err.message : String(err);
}

export function ReviewQueue({ token }: { token: string }) {
  const [data, setData] = useState<Loaded | null>(null);
  const [version, setVersion] = useState(0);
  const [overturn, setOverturn] = useState(false);
  const [label, setLabel] = useState<string>("neutral");
  const [targets, setTargets] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let alive = true;
    Promise.all([
      apiFetch<{ items: ReviewItem[] }>("/v1/review/queue?limit=20", {}, token),
      apiFetch<ReviewStats>("/v1/review/stats", {}, token),
    ])
      .then(([q, stats]) => alive && setData({ items: q.items, stats }))
      .catch((err) => toast.error(errorText(err)));
    return () => {
      alive = false;
    };
  }, [token, version]);

  const item = data?.items[0];

  function startOverturn() {
    setLabel(item?.feedback?.correct_label ?? "neutral");
    setTargets(item?.feedback?.correct_target_groups ?? []);
    setOverturn(true);
  }

  async function submit(action: ReviewAction) {
    if (!item) return;
    let body: DecisionBody;
    try {
      body = decisionBody(action, action === "overturn" ? label : undefined, targets, note);
    } catch (e) {
      toast.error((e as Error).message);
      return;
    }
    setBusy(true);
    try {
      await apiFetch(
        `/v1/review/${item.id}/decision`,
        { method: "POST", body: JSON.stringify(body) },
        token,
      );
      toast.success("Saved");
      setOverturn(false);
      setTargets([]);
      setNote("");
      setVersion((v) => v + 1);
    } catch (err) {
      toast.error(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  if (!data) return <p className="text-sm text-muted-foreground">Loading…</p>;
  const progress = retrainProgress(data.stats);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h1 className="text-xl font-semibold">Review queue</h1>
        <div
          className="flex flex-wrap gap-4 text-sm text-muted-foreground"
          data-testid="review-stats"
        >
          <span>{data.stats.pending} pending</span>
          <span>{formatKappa(data.stats.kappa, data.stats.kappa_n)}</span>
          <span className={progress.ready ? "font-medium text-foreground" : ""}>
            {progress.text}
          </span>
        </div>
      </div>
      {!item ? (
        <p className="text-sm text-muted-foreground">Queue is empty.</p>
      ) : (
        <div className="space-y-4" data-testid="review-item" data-item-id={item.id}>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Badge variant="outline">{item.reason}</Badge>
            {item.stage === "second" && <Badge variant="secondary">second review</Badge>}
            <Badge variant="outline">{item.endpoint}</Badge>
            <Badge variant="outline">{item.language_detected}</Badge>
            <span className="font-mono text-muted-foreground">{item.model_version}</span>
          </div>
          <div data-testid="review-input">
            {item.input_text === null ? (
              <p className="text-sm italic text-muted-foreground">
                Input not stored (the key does not store inputs, or the input was deleted or
                purged).
              </p>
            ) : (
              <HighlightedText text={item.input_text} spans={item.explanation.spans} />
            )}
          </div>
          <DecisionCard decision={item.decision} />
          {item.feedback && (
            <p className="rounded-md border p-3 text-sm">
              Developer says <strong>{item.feedback.correct_label}</strong>
              {item.feedback.note ? `: “${item.feedback.note}”` : ""}
            </p>
          )}
          {!overturn ? (
            <div className="flex gap-2">
              <Button disabled={busy} onClick={() => submit("agree")}>
                Agree
              </Button>
              <Button disabled={busy} variant="outline" onClick={startOverturn}>
                Overturn
              </Button>
              <Button disabled={busy} variant="ghost" onClick={() => submit("skip")}>
                Skip
              </Button>
            </div>
          ) : (
            <form
              className="space-y-3 rounded-md border p-3"
              onSubmit={(e) => {
                e.preventDefault();
                submit("overturn");
              }}
            >
              <div className="space-y-1">
                <Label htmlFor="rv-label">Correct label</Label>
                <select
                  id="rv-label"
                  className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                >
                  {LABELS.map((l) => (
                    <option key={l}>{l}</option>
                  ))}
                </select>
              </div>
              {label === "hate" && (
                <fieldset className="space-y-1">
                  <legend className="text-sm font-medium">Target groups</legend>
                  <div className="flex flex-wrap gap-3">
                    {TARGET_GROUPS.map((g) => (
                      <label key={g} className="flex items-center gap-1 text-sm">
                        <input
                          type="checkbox"
                          checked={targets.includes(g)}
                          onChange={(e) =>
                            setTargets((t) =>
                              e.target.checked ? [...t, g] : t.filter((x) => x !== g),
                            )
                          }
                        />
                        {g}
                      </label>
                    ))}
                  </div>
                </fieldset>
              )}
              <div className="space-y-1">
                <Label htmlFor="rv-note">Note (optional)</Label>
                <Textarea
                  id="rv-note"
                  maxLength={500}
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                />
              </div>
              <div className="flex gap-2">
                <Button type="submit" disabled={busy}>
                  Submit overturn
                </Button>
                <Button type="button" variant="ghost" onClick={() => setOverturn(false)}>
                  Cancel
                </Button>
              </div>
            </form>
          )}
        </div>
      )}
    </div>
  );
}
