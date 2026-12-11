"use client";

import { ModelsTable } from "@/components/models-table";
import { RequireSession } from "@/components/require-session";
import { RoleGate } from "@/components/role-gate";

export default function ModelsPage() {
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="admin">
          <ModelsTable token={token} />
        </RoleGate>
      )}
    </RequireSession>
  );
}
