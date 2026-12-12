"use client";

import { useState } from "react";
import { toast } from "sonner";
import { FeedbackDialog } from "@/components/feedback-dialog";
import { ThreadGraph } from "@/components/thread-graph";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ApiProblem } from "@/lib/api";
import { graphAuthors, moderateThread, parseThread } from "@/lib/thread";
import type { ThreadMessageIn, ThreadModerationResponse } from "@/lib/types";

const LANGS = [
  ["auto", "Detect per message"],
  ["en", "English"],
  ["ur", "Urdu"],
  ["ur-Latn", "Roman Urdu"],
] as const;

const LABEL_VARIANT = {
  hate: "destructive",
  harassment: "destructive",
  offensive: "secondary",
  neutral: "outline",
} as const;

const PLACEHOLDER = "u1: first message\nu2 > m1: a reply to message 1\nu3: @u1 a mention";

export function ThreadPlayground({ apiKey }: { apiKey: string }) {
  const [input, setInput] = useState("");
  const [language, setLanguage] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{
    messages: ThreadMessageIn[];
    res: ThreadModerationResponse;
  } | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    let messages: ThreadMessageIn[];
    try {
      messages = parseThread(input);
    } catch (err) {
      toast.error((err as Error).message);
      return;
    }
    if (messages.length < 2) {
      toast.error("A thread needs at least 2 messages");
      return;
    }
    setBusy(true);
    try {
      const res = await moderateThread(messages, language, apiKey);
      setResult({ messages, res });
    } catch (err) {
      toast.error(
        err instanceof ApiProblem ? `${err.problem.title}: ${err.problem.detail}` : String(err),
      );
    } finally {
      setBusy(false);
    }
  }

  const t = result?.res.thread;
  const byId = new Map(result?.messages.map((m) => [m.id, m]) ?? []);
  const names = (xs: { author_id: string }[]) => xs.map((x) => x.author_id).join(", ") || "none";

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <form onSubmit={submit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="thread-input">Thread messages</Label>
          <Textarea
            id="thread-input"
            rows={10}
            required
            placeholder={PLACEHOLDER}
            value={input}
            onChange={(e) => setInput(e.target.value)}
          />
          <p className="text-xs text-muted-foreground">
            One message per line: <code>author: text</code>. Reply to a message with{" "}
            <code>author &gt; m2: text</code>. Messages are numbered m1, m2, … in order.
          </p>
        </div>
        <div className="space-y-2">
          <Label htmlFor="thread-lang">Message language</Label>
          <select
            id="thread-lang"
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
        <Button type="submit" disabled={busy || !apiKey || !input.trim()}>
          {busy ? "Checking…" : "Moderate thread"}
        </Button>
      </form>

      <section className="space-y-4" aria-live="polite">
        {result && t ? (
          <>
            <Card>
              <CardHeader className="flex flex-row items-center gap-3">
                <CardTitle className="text-base">Thread</CardTitle>
                <Badge
                  data-testid="thread-pattern"
                  variant={t.pattern === "none" ? "outline" : "destructive"}
                >
                  {t.pattern}
                </Badge>
              </CardHeader>
              <CardContent className="text-sm">
                <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
                  <dt className="text-muted-foreground">Harassment score</dt>
                  <dd data-testid="thread-score">{Math.round(t.harassment_score * 100)}%</dd>
                  <dt className="text-muted-foreground">Severity</dt>
                  <dd>{t.severity}</dd>
                  <dt className="text-muted-foreground">Recommended action</dt>
                  <dd>{t.recommended_action}</dd>
                  <dt className="text-muted-foreground">Offenders</dt>
                  <dd data-testid="thread-offenders">{names(t.offenders)}</dd>
                  <dt className="text-muted-foreground">Targets</dt>
                  <dd data-testid="thread-targets">{names(t.targets)}</dd>
                </dl>
              </CardContent>
            </Card>
            <ThreadGraph
              authors={graphAuthors(result.messages, t.edges)}
              edges={t.edges}
              offenders={t.offenders.map((o) => o.author_id)}
              targets={t.targets.map((o) => o.author_id)}
            />
            <ol className="space-y-1 text-sm">
              {result.res.messages.map((m) => (
                <li key={m.id} className="flex items-start gap-2">
                  <span className="w-8 font-mono text-xs text-muted-foreground">{m.id}</span>
                  <span className="font-medium">{byId.get(m.id)?.author_id}</span>
                  <span className="flex-1 break-words">{byId.get(m.id)?.text}</span>
                  <Badge data-testid="message-label" variant={LABEL_VARIANT[m.decision.label]}>
                    {m.decision.label}
                  </Badge>
                </li>
              ))}
            </ol>
            <p className="text-xs text-muted-foreground">
              {result.res.model_version} · {result.res.latency_ms} ms ·{" "}
              <span className="font-mono">{result.res.request_id}</span>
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
