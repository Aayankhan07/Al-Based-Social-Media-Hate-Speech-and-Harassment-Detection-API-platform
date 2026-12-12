import { apiFetch } from "@/lib/api";
import type { ThreadEdge, ThreadMessageIn, ThreadModerationResponse } from "@/lib/types";

const LINE = /^([^\s:>]+)\s*(?:>\s*(\S+?))?\s*:\s*(.+)$/;

/** One message per line: `author: text`, or `author > m2: text` to reply to message m2.
 *  Messages are numbered m1, m2, … in order; blank lines are skipped. */
export function parseThread(input: string): ThreadMessageIn[] {
  const out: ThreadMessageIn[] = [];
  input.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return;
    const m = LINE.exec(line);
    if (!m)
      throw new Error(`Line ${i + 1}: write it as "author: message" or "author > m1: message"`);
    const replyTo = m[2] ?? null;
    if (replyTo && !out.some((o) => o.id === replyTo)) {
      throw new Error(`Line ${i + 1}: there is no earlier message ${replyTo}`);
    }
    out.push({ id: `m${out.length + 1}`, author_id: m[1], text: m[3].trim(), reply_to: replyTo });
  });
  return out;
}

export type Point = { x: number; y: number };

// `+ 0` turns -0 into 0.
const r2 = (v: number) => Math.round(v * 100) / 100 + 0;

/** Authors evenly on a circle, first at the top, clockwise. */
export function circleLayout(ids: string[], size: number): Record<string, Point> {
  const c = size / 2;
  const rad = ids.length > 1 ? size * 0.38 : 0;
  return Object.fromEntries(
    ids.map((id, i) => {
      const a = (2 * Math.PI * i) / ids.length - Math.PI / 2;
      return [id, { x: r2(c + rad * Math.cos(a)), y: r2(c + rad * Math.sin(a)) }];
    }),
  );
}

/** Stroke width 1–6, proportional to the edge's share of the heaviest edge. */
export function edgeWidth(weight: number, max: number): number {
  return max <= 0 ? 1 : 1 + 5 * Math.min(weight / max, 1);
}

/** Moves `to` back towards `from` by `pad`, so an arrowhead stops at the node's edge. */
export function shorten(from: Point, to: Point, pad: number): Point {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy);
  if (len === 0) return to;
  const k = Math.max(len - pad, 0) / len;
  return { x: r2(from.x + dx * k), y: r2(from.y + dy * k) };
}

/** Authors in order of first message, then authors that appear only in edges. */
export function graphAuthors(messages: ThreadMessageIn[], edges: ThreadEdge[]): string[] {
  const seen: string[] = [];
  for (const id of [
    ...messages.map((m) => m.author_id),
    ...edges.flatMap((e) => [e.source, e.target]),
  ]) {
    if (!seen.includes(id)) seen.push(id);
  }
  return seen;
}

export function moderateThread(messages: ThreadMessageIn[], language: string, key: string) {
  return apiFetch<ThreadModerationResponse>(
    "/v1/moderate/thread",
    { method: "POST", body: JSON.stringify({ messages, language }) },
    key,
  );
}
