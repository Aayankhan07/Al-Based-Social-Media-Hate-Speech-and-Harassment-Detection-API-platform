import type { Usage } from "./types";

export const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;
export type ChartRow = { date: string } & Record<(typeof LABELS)[number], number>;

function nextDay(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + 1);
  return d.toISOString().slice(0, 10);
}

/** One row per day in [from, to]; days without requests are zero rows, not gaps. */
export function toChartRows(usage: Usage): ChartRow[] {
  const byDate = new Map(usage.days.map((d) => [d.date, d]));
  const rows: ChartRow[] = [];
  for (let day = usage.from; day <= usage.to; day = nextDay(day)) {
    const labels = byDate.get(day)?.by_label ?? {};
    rows.push({
      date: day,
      hate: labels.hate ?? 0,
      offensive: labels.offensive ?? 0,
      harassment: labels.harassment ?? 0,
      neutral: labels.neutral ?? 0,
    });
  }
  return rows;
}
