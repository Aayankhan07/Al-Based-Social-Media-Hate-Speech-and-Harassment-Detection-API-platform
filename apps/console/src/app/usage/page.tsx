"use client";

import { Suspense, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from "recharts";
import { toast } from "sonner";
import { KeyPicker } from "@/components/key-picker";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiProblem, apiFetch } from "@/lib/api";
import type { Usage } from "@/lib/types";
import { LABELS, toChartRows } from "@/lib/usage";

const COLOR: Record<(typeof LABELS)[number], string> = {
  hate: "var(--series-1)",
  offensive: "var(--series-2)",
  harassment: "var(--series-3)",
  neutral: "var(--series-4)",
};

const isoDay = (d: Date) => d.toISOString().slice(0, 10);

function UsageView() {
  const today = new Date();
  const [apiKey, setApiKey] = useState("");
  const [from, setFrom] = useState(isoDay(new Date(today.getTime() - 29 * 864e5)));
  const [to, setTo] = useState(isoDay(today));
  const [usage, setUsage] = useState<Usage | null>(null);
  const [table, setTable] = useState(false);

  async function load(e: React.FormEvent) {
    e.preventDefault();
    try {
      setUsage(await apiFetch<Usage>(`/v1/usage?from=${from}&to=${to}`, {}, apiKey));
    } catch (err) {
      toast.error(err instanceof ApiProblem ? `${err.problem.title}: ${err.problem.detail}` : String(err));
    }
  }

  const rows = usage ? toChartRows(usage) : [];

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Usage</h1>
      <form onSubmit={load} className="flex flex-wrap items-end gap-4">
        <div className="min-w-64 flex-1">
          <KeyPicker value={apiKey} onChange={setApiKey} />
        </div>
        <div className="space-y-2">
          <Label htmlFor="from">From</Label>
          <Input id="from" type="date" value={from} max={to} onChange={(e) => setFrom(e.target.value)} />
        </div>
        <div className="space-y-2">
          <Label htmlFor="to">To</Label>
          <Input id="to" type="date" value={to} min={from} onChange={(e) => setTo(e.target.value)} />
        </div>
        <Button type="submit" disabled={!apiKey}>
          Show usage
        </Button>
      </form>

      {usage && (
        <section className="space-y-4">
          <div className="flex items-baseline justify-between">
            <p>
              <span className="text-3xl font-semibold tabular-nums">{usage.total.toLocaleString()}</span>{" "}
              <span className="text-sm text-muted-foreground">
                requests by {usage.key_prefix}… from {usage.from} to {usage.to}
              </span>
            </p>
            <Button variant="ghost" size="sm" onClick={() => setTable((v) => !v)}>
              {table ? "Show chart" : "Show table"}
            </Button>
          </div>
          {table ? (
            <table className="w-full text-sm tabular-nums">
              <thead className="text-left text-muted-foreground">
                <tr>
                  <th className="py-1 font-normal">Date</th>
                  {LABELS.map((l) => (
                    <th key={l} className="py-1 text-right font-normal">
                      {l}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.date} className="border-t">
                    <td className="py-1">{r.date}</td>
                    {LABELS.map((l) => (
                      <td key={l} className="py-1 text-right">
                        {r[l]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <BarChart
              width={900}
              height={320}
              data={rows}
              margin={{ top: 8, right: 8, bottom: 8, left: 0 }}
              style={{ maxWidth: "100%" }}
              responsive
              accessibilityLayer
            >
              <CartesianGrid vertical={false} stroke="var(--border)" />
              <XAxis dataKey="date" tickLine={false} axisLine={false} fontSize={12} />
              <YAxis allowDecimals={false} tickLine={false} axisLine={false} fontSize={12} width={40} />
              <Tooltip
                cursor={{ fill: "var(--muted)" }}
                itemSorter={(item) => LABELS.indexOf(item.dataKey as (typeof LABELS)[number])}
              />
              <Legend
                itemSorter={null}
                formatter={(value) => <span style={{ color: "var(--foreground)" }}>{value}</span>}
              />
              {LABELS.map((l, i) => (
                <Bar
                  key={l}
                  dataKey={l}
                  stackId="labels"
                  fill={COLOR[l]}
                  stroke="var(--background)"
                  strokeWidth={2}
                  radius={i === LABELS.length - 1 ? [4, 4, 0, 0] : 0}
                  isAnimationActive={false}
                />
              ))}
            </BarChart>
          )}
        </section>
      )}
    </div>
  );
}

// The default date range depends on "now", so it renders under Suspense (Cache Components).
export default function UsagePage() {
  return (
    <Suspense fallback={<p className="text-sm text-muted-foreground">Loading…</p>}>
      <UsageView />
    </Suspense>
  );
}
