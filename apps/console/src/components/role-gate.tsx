"use client";

import { hasRole } from "@/lib/roles";
import type { Role } from "@/lib/types";
import { useMe } from "@/lib/use-me";

export function RoleGate({
  token,
  role,
  children,
}: {
  token: string;
  role: Role;
  children: React.ReactNode;
}) {
  const { me, loading } = useMe(token);
  if (loading) return <p className="text-sm text-muted-foreground">Loading…</p>;
  if (!hasRole(me?.role, role))
    return (
      <div className="space-y-2 text-sm">
        <p>This page needs the {role} role.</p>
        <p className="text-muted-foreground">
          An admin grants it with{" "}
          <code className="font-mono">
            python -m moderation_api.cli set-role --id {me?.id ?? "<your user id>"} --role {role}
          </code>
        </p>
      </div>
    );
  return <>{children}</>;
}
