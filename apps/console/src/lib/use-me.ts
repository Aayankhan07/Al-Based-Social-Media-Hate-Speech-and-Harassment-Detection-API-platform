"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "./api";
import type { Me } from "./types";

/** The signed-in console user's id, email and role from GET /v1/me. */
export function useMe(token: string | null): { me: Me | null; loading: boolean } {
  const [result, setResult] = useState<{ token: string; me: Me | null } | null>(null);
  useEffect(() => {
    if (!token) return;
    let alive = true;
    apiFetch<Me>("/v1/me", {}, token)
      .then((me) => alive && setResult({ token, me }))
      .catch(() => alive && setResult({ token, me: null }));
    return () => {
      alive = false;
    };
  }, [token]);
  if (!token) return { me: null, loading: false };
  if (!result || result.token !== token) return { me: null, loading: true };
  return { me: result.me, loading: false };
}
