import { circleLayout, edgeWidth, shorten } from "@/lib/thread";
import type { ThreadEdge } from "@/lib/types";

const SIZE = 320;
const R = 18;

export function ThreadGraph({
  authors,
  edges,
  offenders,
  targets,
}: {
  authors: string[];
  edges: ThreadEdge[];
  offenders: string[];
  targets: string[];
}) {
  const pos = circleLayout(authors, SIZE);
  const max = Math.max(0, ...edges.map((e) => e.weight));
  return (
    <svg
      viewBox={`0 0 ${SIZE} ${SIZE}`}
      className="w-full max-w-sm rounded-md border"
      role="img"
      aria-label="Who targeted whom: arrows point from author to target; thicker means more severe"
    >
      <defs>
        <marker
          id="thread-arrow"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
        </marker>
      </defs>
      {edges.map((e) => {
        const a = pos[e.source];
        const b = pos[e.target];
        if (!a || !b) return null;
        const end = shorten(a, b, R + 4);
        const abusive = e.count > 0;
        return (
          <line
            key={`${e.source}->${e.target}`}
            data-testid="graph-edge"
            data-source={e.source}
            data-target={e.target}
            x1={a.x}
            y1={a.y}
            x2={end.x}
            y2={end.y}
            stroke="currentColor"
            strokeWidth={edgeWidth(e.weight, max)}
            opacity={abusive ? 1 : 0.35}
            className={abusive ? "text-destructive" : "text-muted-foreground"}
            markerEnd="url(#thread-arrow)"
          >
            <title>{`${e.source} → ${e.target}: ${e.count} flagged, weight ${e.weight.toFixed(2)}`}</title>
          </line>
        );
      })}
      {authors.map((id) => {
        const p = pos[id];
        const offender = offenders.includes(id);
        const target = targets.includes(id);
        return (
          <g key={id} data-testid="graph-node" data-author={id}>
            <circle
              cx={p.x}
              cy={p.y}
              r={R}
              strokeWidth={target ? 3 : 1.5}
              className={
                offender
                  ? "fill-destructive/20 stroke-destructive"
                  : target
                    ? "fill-muted stroke-foreground"
                    : "fill-background stroke-muted-foreground"
              }
            />
            <text
              x={p.x}
              y={p.y}
              textAnchor="middle"
              dominantBaseline="central"
              className="fill-foreground text-[10px]"
            >
              {id.length > 6 ? `${id.slice(0, 5)}…` : id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
