import type { Span } from "./types";

export type Segment = { text: string; weight: number | null };

/** Split `text` into runs that share the max weight of the spans covering them. */
export function mergeSpans(text: string, spans: Span[]): Segment[] {
  const w = new Array<number | null>(text.length).fill(null);
  for (const s of spans)
    for (let i = s.start; i < s.end && i < text.length; i++) w[i] = Math.max(w[i] ?? 0, s.weight);
  const out: Segment[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = out[out.length - 1];
    if (last && last.weight === w[i]) last.text += text[i];
    else out.push({ text: text[i], weight: w[i] });
  }
  return out;
}
