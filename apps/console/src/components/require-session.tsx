"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";
import { authErrorFromUrl } from "@/lib/auth";
import { useSession } from "@/lib/supabase";

const noSubscribe = () => () => {};

export function RequireSession({ children }: { children: (token: string) => React.ReactNode }) {
  const { token, ready } = useSession();
  const authError = useSyncExternalStore(
    noSubscribe,
    () => authErrorFromUrl(window.location.href),
    () => null,
  );
  if (!ready) return <p className="text-sm text-muted-foreground">Loading…</p>;
  if (!token)
    return (
      <div className="space-y-2">
        {authError && <p className="text-sm text-destructive">Sign-in failed: {authError}</p>}
        <p className="text-sm">
          <Link href="/login" className="underline">
            Sign in
          </Link>{" "}
          to manage keys and see usage.
        </p>
      </div>
    );
  return <>{children(token)}</>;
}
