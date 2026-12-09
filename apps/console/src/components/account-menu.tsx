"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { emailFromToken } from "@/lib/auth";
import { getSupabase, useSession } from "@/lib/supabase";

export function AccountMenu() {
  const { token, ready } = useSession();
  const router = useRouter();
  if (!ready) return <span className="ml-auto" />;
  if (!token)
    return (
      <Link href="/login" className="ml-auto text-muted-foreground hover:text-foreground">
        Sign in
      </Link>
    );
  async function signOut() {
    await getSupabase().auth.signOut();
    router.push("/login");
  }
  return (
    <span className="ml-auto flex items-center gap-4">
      <span className="text-muted-foreground">{emailFromToken(token) ?? "Signed in"}</span>
      <button type="button" onClick={signOut} className="hover:underline">
        Sign out
      </button>
    </span>
  );
}
