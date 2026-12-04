"use client";

import Link from "next/link";
import { useSession } from "@/lib/supabase";

export function RequireSession({ children }: { children: (token: string) => React.ReactNode }) {
  const { token, ready } = useSession();
  if (!ready) return <p className="text-sm text-muted-foreground">Loading…</p>;
  if (!token)
    return (
      <p className="text-sm">
        <Link href="/login" className="underline">
          Sign in
        </Link>{" "}
        to manage keys and see usage.
      </p>
    );
  return <>{children(token)}</>;
}
