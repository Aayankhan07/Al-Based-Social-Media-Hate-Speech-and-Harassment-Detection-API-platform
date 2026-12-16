"use client";

import { useState } from "react";
import { toast } from "sonner";
import { DecisionCard } from "@/components/decision-card";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { HighlightedText } from "@/components/highlighted-text";
import { ImagePlayground } from "@/components/image-playground";
import { PlaygroundKeyPicker } from "@/components/playground-key-picker";
import { PostingWarning } from "@/components/posting-warning";
import { ThreadPlayground } from "@/components/thread-playground";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { API_BASE, ApiProblem, apiFetch } from "@/lib/api";
import { waitForExplanation } from "@/lib/explanation";
import type { TextModerationResponse } from "@/lib/types";

const LANGS = [
  ["auto", "Detect automatically"],
  ["en", "English"],
  ["ur", "Urdu"],
  ["ur-Latn", "Roman Urdu"],
] as const;

export default function PlaygroundPage() {
  const [apiKey, setApiKey] = useState("");
  const [text, setText] = useState("");
  const [language, setLanguage] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ text: string; res: TextModerationResponse } | null>(null);
  const [showRaw, setShowRaw] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      const res = await apiFetch<TextModerationResponse>(
        "/v1/moderate/text",
        { method: "POST", body: JSON.stringify({ text, language }) },
        apiKey,
      );
      setResult({ text, res });
      setBusy(false);
      if (res.explanation.method === "pending") {
        // Highlights are computed after the decision; fetch them when ready.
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

  function copyCurl() {
    const body = JSON.stringify({ text, language }).replaceAll("'", "'\\''");
    navigator.clipboard.writeText(
      `curl -X POST ${API_BASE}/v1/moderate/text \\\n  -H "Authorization: Bearer $MODERATION_API_KEY" \\\n  -H "content-type: application/json" \\\n  -d '${body}'`,
    );
    toast.success("curl command copied (key left as $MODERATION_API_KEY)");
  }

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Playground</h1>
      <div className="max-w-md">
        <PlaygroundKeyPicker value={apiKey} onChange={setApiKey} />
      </div>
      <Tabs defaultValue="text">
        <TabsList>
          <TabsTrigger value="text">Text</TabsTrigger>
          <TabsTrigger value="image">Image</TabsTrigger>
          <TabsTrigger value="thread">Thread</TabsTrigger>
        </TabsList>
        <TabsContent value="text">
          <div className="grid gap-8 md:grid-cols-2">
            <form onSubmit={submit} className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="text">Text</Label>
                <Textarea
                  id="text"
                  rows={6}
                  required
                  maxLength={10000}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="lang">Language</Label>
                <select
                  id="lang"
                  className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                >
                  {LANGS.map(([v, l]) => (
                    <option key={v} value={v}>
                      {l}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex gap-2">
                <Button type="submit" disabled={busy || !apiKey || !text}>
                  {busy ? "Checking…" : "Moderate"}
                </Button>
                <Button type="button" variant="outline" onClick={copyCurl} disabled={!text}>
                  Copy as curl
                </Button>
              </div>
            </form>

            <section className="space-y-4" aria-live="polite">
              {result ? (
                <>
                  <DecisionCard decision={result.res.decision} />
                  <PostingWarning warning={result.res.warning} />
                  <HighlightedText text={result.text} spans={result.res.explanation.spans} />
                  {result.res.explanation.method === "pending" && (
                    <p className="text-xs text-muted-foreground" data-testid="explanation-pending">
                      Finding the words behind this decision…
                    </p>
                  )}
                  {result.res.explanation.method === "failed" && (
                    <p className="text-xs text-muted-foreground">
                      Word highlights are unavailable for this request.
                    </p>
                  )}
                  <p className="text-xs text-muted-foreground">
                    {result.res.model_version} · {result.res.language_detected} ·{" "}
                    {result.res.latency_ms} ms ·{" "}
                    <span className="font-mono">{result.res.request_id}</span>
                  </p>
                  <div className="flex gap-2">
                    <FeedbackDialog requestId={result.res.request_id} apiKey={apiKey} />
                    <Button variant="ghost" size="sm" onClick={() => setShowRaw((v) => !v)}>
                      {showRaw ? "Hide JSON" : "Show JSON"}
                    </Button>
                  </div>
                  {showRaw && (
                    <pre className="max-h-96 overflow-auto rounded-md bg-muted p-3 text-xs">
                      {JSON.stringify(result.res, null, 2)}
                    </pre>
                  )}
                </>
              ) : (
                <p className="text-sm text-muted-foreground">Results appear here.</p>
              )}
            </section>
          </div>
        </TabsContent>
        <TabsContent value="image">
          <ImagePlayground apiKey={apiKey} />
        </TabsContent>
        <TabsContent value="thread">
          <ThreadPlayground apiKey={apiKey} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
