"use client";

import Link from "next/link";
import { hasRole } from "@/lib/roles";
import { useSession } from "@/lib/supabase";
import { useMe } from "@/lib/use-me";

const LINK = "text-muted-foreground hover:text-foreground";

export function RoleLinks() {
  const { token } = useSession();
  const { me } = useMe(token);
  return (
    <>
      {hasRole(me?.role, "reviewer") && (
        <Link href="/review" className={LINK}>
          Review
        </Link>
      )}
      {hasRole(me?.role, "admin") && (
        <Link href="/admin/models" className={LINK}>
          Models
        </Link>
      )}
    </>
  );
}
