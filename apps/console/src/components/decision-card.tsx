import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ruleNotes } from "@/lib/key-settings";
import type { Decision } from "@/lib/types";

const LABEL_VARIANT = {
  hate: "destructive",
  harassment: "destructive",
  offensive: "secondary",
  neutral: "outline",
} as const;

export function DecisionCard({ decision }: { decision: Decision }) {
  const pct = Math.round(decision.confidence * 100);
  return (
    <Card>
      <CardHeader className="flex flex-row items-center gap-3">
        <CardTitle className="text-base">Decision</CardTitle>
        <Badge data-testid="label-badge" variant={LABEL_VARIANT[decision.label]}>
          {decision.label}
        </Badge>
      </CardHeader>
      <CardContent className="space-y-3 text-sm">
        <div>
          <div className="mb-1 flex justify-between text-muted-foreground">
            <span>Confidence</span>
            <span>{pct}%</span>
          </div>
          <div className="h-2 rounded bg-muted">
            <div className="h-2 rounded bg-foreground" style={{ width: `${pct}%` }} />
          </div>
        </div>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
          <dt className="text-muted-foreground">Severity</dt>
          <dd>{decision.severity}</dd>
          <dt className="text-muted-foreground">Recommended action</dt>
          <dd>{decision.recommended_action}</dd>
          <dt className="text-muted-foreground">Policy category</dt>
          <dd>{decision.policy_category}</dd>
          <dt className="text-muted-foreground">Target groups</dt>
          <dd>{decision.target_groups.length ? decision.target_groups.join(", ") : "none"}</dd>
          <dt className="text-muted-foreground">Needs review</dt>
          <dd>{decision.needs_review ? "yes" : "no"}</dd>
        </dl>
        {ruleNotes(decision.rules_applied, decision.matched_words).map((note) => (
          <p key={note} dir="auto" className="text-muted-foreground" data-testid="rule-note">
            {note}
          </p>
        ))}
      </CardContent>
    </Card>
  );
}
