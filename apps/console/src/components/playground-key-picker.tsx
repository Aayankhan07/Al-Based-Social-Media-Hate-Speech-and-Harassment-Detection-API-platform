"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { KeyPicker } from "@/components/key-picker";
import { Button } from "@/components/ui/button";
import { ApiProblem } from "@/lib/api";
import { emailFromToken } from "@/lib/auth";
import { ensurePlaygroundKey } from "@/lib/playground-key";
import { useSession } from "@/lib/supabase";

type Status = "connecting" | "connected" | "manual" | "failed";

/** Connects the playground with the signed-in user's own test key, so nothing has to be pasted.
 *  Signed-out users, or anyone who wants a different key, can still paste one. */
export function PlaygroundKeyPicker({
  value,
  onChange,
}: {
  value: string;
  onChange: (v: string) => void;
}) {
  const { token, ready } = useSession();
  const [status, setStatus] = useState<Status>("connecting");
  const [error, setError] = useState("");
  const email = token ? emailFromToken(token) : null;

  useEffect(() => {
    if (!ready || !token || status !== "connecting") return;
    let alive = true;
    ensurePlaygroundKey(token, email ?? "me", localStorage)
      .then((key) => {
        if (!alive) return;
        onChange(key);
        setStatus("connected");
      })
      .catch((err) => {
        if (!alive) return;
        setError(err instanceof ApiProblem ? err.problem.title : String(err));
        setStatus("failed");
      });
    return () => {
      alive = false;
    };
  }, [ready, token, email, status, onChange]);

  if (!ready) return <p className="text-sm text-muted-foreground">Loading…</p>;

  if (!token || status === "manual" || status === "failed") {
    return (
      <div className="space-y-2">
        <KeyPicker value={value} onChange={onChange} />
        {!token && (
          <p className="text-xs text-muted-foreground">
            <Link href="/login" className="underline">
              Sign in
            </Link>{" "}
            to connect automatically.
          </p>
        )}
        {status === "failed" && (
          <p className="text-xs text-destructive">
            Could not connect automatically ({error}). Paste a key instead.
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-1">
      <p className="text-sm font-medium">API key</p>
      <div className="flex items-center gap-3">
        <p className="text-sm" data-testid="playground-key-status">
          {status === "connected" ? (
            <>
              Connected with your playground key{" "}
              <span className="font-mono text-xs text-muted-foreground">{value.slice(0, 16)}…</span>
            </>
          ) : (
            "Connecting…"
          )}
        </p>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => {
            onChange("");
            setStatus("manual");
          }}
        >
          Use another key
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        A test key named &quot;Playground (auto)&quot; is created for you and listed on the Keys
        page.
      </p>
    </div>
  );
}
