/** Preview of the "are you sure?" text an app can show before its user posts. */
export function PostingWarning({ warning }: { warning?: string | null }) {
  if (!warning) return null;
  return (
    <div className="rounded-md border p-3 text-sm" data-testid="posting-warning">
      <p className="text-xs text-muted-foreground">Warning your app can show before posting</p>
      <p dir="auto" className="mt-1">
        {warning}
      </p>
    </div>
  );
}
