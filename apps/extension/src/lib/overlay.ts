import { segments } from "./offsets";
import type { ExplainReply, Span, Verdict } from "./types";
import type { CommentRef } from "./youtube";

function button(label: string): HTMLButtonElement {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  return b;
}

/** Highlight spans with DOM nodes only; comment text is never parsed as HTML. */
export function renderSpans(panel: HTMLElement, text: string, spans: Span[]): void {
  panel.replaceChildren();
  if (!spans.length) {
    panel.textContent = "No word-level explanation for this comment.";
    return;
  }
  for (const seg of segments(text, spans)) {
    if (seg.weight === null) {
      panel.append(document.createTextNode(seg.text));
    } else {
      const mark = document.createElement("mark");
      mark.textContent = seg.text;
      mark.title = `weight ${seg.weight.toFixed(2)}`;
      panel.append(mark);
    }
  }
}

export const MAX_CHARS = 10000;

/** The text a request carries for an element: trimmed and cut to the API limit. */
export function commentText(el: HTMLElement): string {
  return (el.textContent ?? "").trim().slice(0, MAX_CHARS);
}

/** True while the element is on the page and still shows the comment this ref was made from. */
export function isLive(c: CommentRef): boolean {
  if (!c.textEl.isConnected) return false;
  if (c.textEl.dataset.modId !== undefined && c.textEl.dataset.modId !== c.id) return false;
  return commentText(c.textEl) === c.text;
}

/** Remove the blur and the bar this module added next to a comment text element. */
export function clearVerdict(textEl: HTMLElement): void {
  textEl.classList.remove("mod-blur");
  const next = textEl.nextElementSibling;
  if (next?.classList.contains("mod-bar")) next.remove();
}

export function applyVerdict(c: CommentRef, v: Verdict, explain: (requestId: string) => Promise<ExplainReply>): void {
  // The element may have been reused for another comment while the request was in flight.
  if (!isLive(c)) return;
  if (c.textEl.dataset.modRevealed === c.id) return; // the user chose to see it
  clearVerdict(c.textEl);
  if (!v.blur) return;
  c.textEl.classList.add("mod-blur");
  const bar = document.createElement("div");
  bar.className = "mod-bar";
  const label = document.createElement("span");
  label.textContent = `${v.label} · ${v.severity}`;
  const why = button("Why?");
  const show = button("Show anyway");
  show.addEventListener("click", () => {
    c.textEl.classList.remove("mod-blur");
    c.textEl.dataset.modRevealed = c.id;
    show.remove();
  });
  let panel: HTMLElement | null = null;
  why.addEventListener("click", async () => {
    why.disabled = true;
    if (!panel) {
      panel = document.createElement("div");
      panel.className = "mod-why";
      bar.append(panel);
    }
    if (v.spans.length || !v.explainable) {
      renderSpans(panel, c.text, v.spans);
      return;
    }
    panel.textContent = "Finding the words behind this decision…";
    try {
      const r = await explain(v.requestId);
      if (r?.explanation) {
        renderSpans(panel, c.text, r.explanation.spans);
        return;
      }
      panel.textContent = r?.error ?? "No explanation available.";
    } catch {
      panel.textContent = "No explanation available.";
    }
    why.disabled = false; // failed or not ready: allow another try
  });
  bar.append(label, why, show);
  c.textEl.insertAdjacentElement("afterend", bar);
}
