"use client";

import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { HighlightedText } from "@/components/highlighted-text";
import { PostingWarning } from "@/components/posting-warning";
import { RegionOverlay } from "@/components/region-overlay";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProblem } from "@/lib/api";
import { waitForExplanation } from "@/lib/explanation";
import { isCurrentPreview, moderateImage, spanText } from "@/lib/image";
import type { ImageModerationResponse } from "@/lib/types";

export function ImagePlayground({ apiKey }: { apiKey: string }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [caption, setCaption] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{
    caption: string;
    res: ImageModerationResponse;
    preview: string;
  } | null>(null);

  // DECISION: object URLs are created in the change handler, kept in state, and revoked when
  // replaced or on unmount, so a displayed result's preview is never revoked under it.
  const urlRef = useRef<string | null>(null);
  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    [],
  );

  function onFile(f: File | null) {
    if (!f) return; // dialog cancelled: keep the current file and result
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = URL.createObjectURL(f);
    urlRef.current = url;
    setFile(f);
    setPreview(url);
    setResult(null);
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || !preview) return;
    const captured = preview;
    setBusy(true);
    try {
      const res = await moderateImage(file, caption, "auto", apiKey);
      // A newer file was chosen while this request ran: drop the stale response.
      if (!isCurrentPreview(urlRef.current, captured)) return;
      setResult({ caption, res, preview: captured });
      setBusy(false);
      if (res.explanation.method === "pending") {
        const done = await waitForExplanation(res.request_id, apiKey);
        if (!isCurrentPreview(urlRef.current, captured)) return;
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
            onChange={(e) => onFile(e.target.files?.[0] ?? null)}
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
        {result ? (
          <>
            <DecisionCard decision={result.res.decision} />
            <PostingWarning warning={result.res.warning} />
            <RegionOverlay src={result.preview} regions={result.res.explanation.regions ?? []} />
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
