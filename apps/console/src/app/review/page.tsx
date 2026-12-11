"use client";

import { RequireSession } from "@/components/require-session";
import { ReviewQueue } from "@/components/review-queue";
import { RoleGate } from "@/components/role-gate";

export default function ReviewPage() {
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="reviewer">
          <ReviewQueue token={token} />
        </RoleGate>
      )}
    </RequireSession>
  );
}
