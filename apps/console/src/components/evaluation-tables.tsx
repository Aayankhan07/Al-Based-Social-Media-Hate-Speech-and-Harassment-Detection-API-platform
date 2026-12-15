import type { ReactNode } from "react";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  LABELS,
  benchmarkRows,
  biasRows,
  confusionRows,
  fmt,
  languageRows,
  overallRow,
  pct,
  robustnessRows,
  subsetNote,
  type ActiveModel,
  type ModelMetrics,
} from "@/lib/evaluation";

function Section({
  title,
  testId,
  children,
}: {
  title: string;
  testId: string;
  children: ReactNode;
}) {
  return (
    <section className="space-y-2" data-testid={testId}>
      <h3 className="text-base font-semibold">{title}</h3>
      {children}
    </section>
  );
}

function Pending({ what }: { what: string }) {
  return (
    <p className="text-sm text-muted-foreground">
      Pending: {what} not in this version&apos;s metrics.
    </p>
  );
}

function Grid({ head, rows }: { head: string[]; rows: (string | number | null)[][] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {head.map((h) => (
            <TableHead key={h}>{h}</TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r, i) => (
          <TableRow key={i}>
            {r.map((c, j) => (
              <TableCell key={j}>{c ?? "unknown"}</TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export function ModelCard({ model }: { model: ActiveModel }) {
  const raw: unknown = model.metrics;
  const m: ModelMetrics =
    raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as ModelMetrics) : {};
  const langs = languageRows(m);
  const overall = overallRow(m);
  const conf = confusionRows(m);
  const bias = biasRows(m);
  const rob = robustnessRows(m);
  const t = m.bias?.templates;
  const subsets = subsetNote(m);
  return (
    <article className="space-y-8">
      <h2 className="text-lg font-semibold">
        {model.detector} model <span className="font-mono">{model.model_version}</span>
      </h2>
      <Section title="Macro-F1 per language" testId="per-language">
        {overall || langs.length ? (
          <Grid
            head={["language", "macro-F1", "n"]}
            rows={[
              ...(overall ? [["overall", overall.macroF1, overall.n]] : []),
              ...langs.map((r) => [r.language, r.macroF1, r.n]),
            ]}
          />
        ) : (
          <Pending what="per-language metrics" />
        )}
      </Section>
      <Section title="Confusion matrix (rows true, columns predicted)" testId="confusion">
        {conf.length ? (
          <Grid
            head={["true \\ predicted", ...LABELS]}
            rows={conf.map((r) => [r.label, ...r.cells])}
          />
        ) : (
          <Pending what="confusion matrix" />
        )}
      </Section>
      <Section title="Robustness (adversarial suite)" testId="robustness">
        {m.robustness && rob.length ? (
          <>
            <p className="text-sm">
              Mean drop {fmt(m.robustness.mean_drop_points, 1)} points; worst{" "}
              {m.robustness.max_drop_attack ?? "none"} {fmt(m.robustness.max_drop_points, 1)}{" "}
              points.
            </p>
            <Grid
              head={["attack", "n", "drop (points)", "label kept"]}
              rows={rob.map((r) => [r.attack, r.n, r.drop, r.kept])}
            />
          </>
        ) : (
          <Pending what="robustness suite" />
        )}
      </Section>
      <Section title="Bias: false positives on identity templates" testId="bias">
        {t && bias.length ? (
          <>
            <p className="text-sm">
              Overall {pct(t.fpr_overall)}; highest group {t.max_group ?? "unknown"}{" "}
              {pct(t.max_group_fpr)}.
            </p>
            <Grid head={["group", "n", "FPR"]} rows={bias.map((r) => [r.group, r.n, r.fpr])} />
          </>
        ) : (
          <Pending what="bias suite" />
        )}
      </Section>
      <Section title="Latency" testId="latency">
        {m.latency_cpu_ms ? (
          <p className="text-sm">
            Single text on CPU: p50 {fmt(m.latency_cpu_ms.p50, 0)} ms, p95{" "}
            {fmt(m.latency_cpu_ms.p95, 0)} ms.
          </p>
        ) : (
          <Pending what="latency" />
        )}
      </Section>
      <Section title="Benchmark against external moderators" testId="benchmark">
        {m.benchmark ? (
          <>
            <Grid
              head={[
                "system",
                "macro-F1",
                "en",
                "ur",
                "ur-Latn",
                "identity FPR",
                "adv. drop",
                "median ms",
                "cost / 1k",
                "items",
                "hardware",
              ]}
              rows={benchmarkRows(m).map((r) => [
                r.system,
                r.overall,
                r.en,
                r.ur,
                r.urLatn,
                r.identityFpr,
                r.advDrop,
                r.latency,
                r.cost,
                r.items,
                r.hardware,
              ])}
            />
            {subsets.length > 0 && (
              <p className="text-sm" data-testid="benchmark-subset">
                Run on a subset, not the full benchmark. {subsets.join("; ")}.
              </p>
            )}
            {m.benchmark.caveat && (
              <p className="text-xs text-muted-foreground">{m.benchmark.caveat}</p>
            )}
          </>
        ) : (
          <Pending what="benchmark" />
        )}
      </Section>
    </article>
  );
}
