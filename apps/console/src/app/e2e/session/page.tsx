"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";
import { setE2EToken } from "@/lib/supabase";

// DECISION: the plan's /__test/session cannot route (Next treats _-prefixed folders as private).
// Only active when NEXT_PUBLIC_E2E=1; stores a test JWT so Playwright can skip Supabase.
function SetSession() {
  const params = useSearchParams();
  const router = useRouter();
  useEffect(() => {
    if (process.env.NEXT_PUBLIC_E2E !== "1") return;
    setE2EToken(params.get("token") ?? "");
    router.replace(params.get("next") ?? "/keys");
  }, [params, router]);
  return <p className="text-sm">{process.env.NEXT_PUBLIC_E2E === "1" ? "Setting session…" : "Not available."}</p>;
}

export default function E2ESessionPage() {
  return (
    <Suspense>
      <SetSession />
    </Suspense>
  );
}
