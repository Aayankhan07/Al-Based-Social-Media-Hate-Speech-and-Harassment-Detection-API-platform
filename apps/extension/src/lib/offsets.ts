import type { Span } from "./types";

/** API spans are Unicode code point offsets (spec 02); JavaScript strings index UTF-16 units. */
export function cpToUtf16(text: string, cp: number): number {
  let i = 0;
  for (let n = 0; n < cp && i < text.length; n++) {
    i += text.codePointAt(i)! > 0xffff ? 2 : 1;
  }
  return i;
}

export function segments(text: string, spans: Span[]): { text: string; weight: number | null }[] {
  const w: (number | null)[] = new Array(text.length).fill(null);
  for (const s of spans) {
    const a = cpToUtf16(text, s.start);
    const b = cpToUtf16(text, s.end);
    for (let i = a; i < b; i++) w[i] = Math.max(w[i] ?? 0, s.weight);
  }
  const out: { text: string; weight: number | null }[] = [];
  for (let i = 0; i < text.length; i++) {
    const last = out[out.length - 1];
    if (last && last.weight === w[i]) last.text += text[i];
    else out.push({ text: text[i], weight: w[i] });
  }
  return out;
}
