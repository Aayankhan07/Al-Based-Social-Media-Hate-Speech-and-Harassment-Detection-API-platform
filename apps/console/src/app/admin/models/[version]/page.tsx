"use client";

import { useParams } from "next/navigation";
import { Suspense } from "react";
import { RequireSession } from "@/components/require-session";
import { RoleGate } from "@/components/role-gate";
import { ShadowReportView } from "@/components/shadow-report";

// DECISION: a client page reading the segment with useParams (wrapped in Suspense, as the
// e2e session page does), so the route renders on demand without generateStaticParams.
function Report() {
  const { version } = useParams<{ version: string }>();
  return (
    <RequireSession>
      {(token) => (
        <RoleGate token={token} role="admin">
          <ShadowReportView token={token} version={decodeURIComponent(version)} />
        </RoleGate>
      )}
    </RequireSession>
  );
}

export default function ShadowReportPage() {
  return (
    <Suspense>
      <Report />
    </Suspense>
  );
}
