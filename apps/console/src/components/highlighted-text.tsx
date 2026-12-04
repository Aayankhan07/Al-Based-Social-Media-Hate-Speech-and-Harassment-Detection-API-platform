import { mergeSpans } from "@/lib/spans";
import type { Span } from "@/lib/types";

export function HighlightedText({ text, spans }: { text: string; spans: Span[] }) {
  return (
    <p className="whitespace-pre-wrap rounded-md border p-3 leading-7" data-testid="highlighted">
      {mergeSpans(text, spans).map((seg, i) =>
        seg.weight === null ? (
          <span key={i}>{seg.text}</span>
        ) : (
          <mark
            key={i}
            title={`weight ${seg.weight.toFixed(2)}`}
            className="rounded px-0.5 text-foreground"
            style={{ backgroundColor: `rgba(220,38,38,${0.15 + 0.6 * seg.weight})` }}
          >
            {seg.text}
          </mark>
        ),
      )}
    </p>
  );
}
