"use client";

import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

/** The API key is pasted for this session only; it lives in React state and is never stored. */
export function KeyPicker({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <div className="space-y-2">
      <Label htmlFor="api-key">API key</Label>
      <Input
        id="api-key"
        type="password"
        autoComplete="off"
        placeholder="mk_test_…"
        value={value}
        onChange={(e) => onChange(e.target.value.trim())}
      />
      <p className="text-xs text-muted-foreground">
        Paste a key from the Keys page. It stays in this tab only and is not saved.
      </p>
    </div>
  );
}
