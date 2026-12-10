"use client";

import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { HighlightedText } from "@/components/highlighted-text";
import { RegionOverlay } from "@/components/region-overlay";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProblem } from "@/lib/api";
import { waitForExplanation } from "@/lib/explanation";
import { moderateImage, spanText } from "@/lib/image";
import type { ImageModerationResponse } from "@/lib/types";

export function ImagePlayground({ apiKey }: { apiKey: string }) {
  const [file, setFile] = useState<File | null>(null);
  const [caption, setCaption] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ caption: string; res: ImageModerationResponse } | null>(
    null,
  );

  // DECISION: derive the object URL with useMemo (no setState in an effect); revoke on change.
  const preview = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    try {
      const res = await moderateImage(file, caption, "auto", apiKey);
      setResult({ caption, res });
      setBusy(false);
      if (res.explanation.method === "pending") {
        const done = await waitForExplanation(res.request_id, apiKey);
        setResult((cur) =>
          cur?.res.request_id === res.request_id
            ? { ...cur, res: { ...cur.res, explanation: done.explanation } }
            : cur,
        );
      }
    } catch (err) {
      toast.error(
        err instanceof ApiProblem ? `${err.problem.title}: ${err.problem.detail}` : String(err),
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <form onSubmit={submit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="image-file">Image file</Label>
          <Input
            id="image-file"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <p className="text-xs text-muted-foreground">PNG, JPEG or WEBP, up to 5 MB.</p>
        </div>
        <div className="space-y-2">
          <Label htmlFor="caption">Caption</Label>
          <Input
            id="caption"
            maxLength={2000}
            value={caption}
            onChange={(e) => setCaption(e.target.value)}
          />
        </div>
        <Button type="submit" disabled={busy || !apiKey || !file}>
          {busy ? "Checking…" : "Moderate image"}
        </Button>
      </form>

      <section className="space-y-4" aria-live="polite">
        {result && preview ? (
          <>
            <DecisionCard decision={result.res.decision} />
            <RegionOverlay src={preview} regions={result.res.explanation.regions ?? []} />
            <HighlightedText
              text={spanText(result.res.ocr_text, result.caption)}
              spans={result.res.explanation.spans}
            />
            {result.res.explanation.method === "pending" && (
              <p className="text-xs text-muted-foreground">
                Finding the words and areas behind this decision…
              </p>
            )}
            <p className="text-xs text-muted-foreground">
              {result.res.model_version} · {result.res.language_detected} · {result.res.latency_ms}{" "}
              ms · <span className="font-mono">{result.res.request_id}</span>
            </p>
            <FeedbackDialog requestId={result.res.request_id} apiKey={apiKey} />
          </>
        ) : (
          <p className="text-sm text-muted-foreground">Results appear here.</p>
        )}
      </section>
    </div>
  );
}
