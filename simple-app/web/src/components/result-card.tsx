import { CircleCheck, OctagonAlert, TriangleAlert } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { type CheckResult, describeResult } from "@/lib/check";

const TONE = {
  safe: { Icon: CircleCheck, color: "text-emerald-700 dark:text-emerald-400" },
  warn: { Icon: TriangleAlert, color: "text-amber-700 dark:text-amber-400" },
  bad: { Icon: OctagonAlert, color: "text-destructive" },
};

export function ResultCard({ result }: { result: CheckResult }) {
  const { title, meaning, tone, sure, language } = describeResult(result);
  const { Icon, color } = TONE[tone];
  return (
    <Card data-testid="result">
      <CardContent className="space-y-4">
        <div className="flex items-start gap-3">
          <Icon className={`mt-0.5 size-6 shrink-0 ${color}`} aria-hidden />
          <div>
            <h2 className={`text-lg font-semibold ${color}`}>{title}</h2>
            <p className="text-muted-foreground">{meaning}</p>
          </div>
        </div>
        {result.needs_person && (
          <p className="rounded-lg bg-muted px-3 py-2">
            The AI can easily be wrong here. A person should look at this one.
          </p>
        )}
        <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2">
          {sure !== null && (
            <>
              <dt className="text-muted-foreground">How sure</dt>
              <dd>{sure}%</dd>
            </>
          )}
          {language && (
            <>
              <dt className="text-muted-foreground">Language</dt>
              <dd>{language}</dd>
            </>
          )}
          {result.words_read !== null && (
            <>
              <dt className="text-muted-foreground">Words in image</dt>
              <dd dir="auto" className="break-words">
                {result.words_read || "None found"}
              </dd>
            </>
          )}
        </dl>
      </CardContent>
    </Card>
  );
}
