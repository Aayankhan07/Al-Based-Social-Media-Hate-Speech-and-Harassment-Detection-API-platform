"use client";

import { createBrowserClient } from "@supabase/ssr";
import type { SupabaseClient } from "@supabase/supabase-js";
import { useEffect, useState, useSyncExternalStore } from "react";

const E2E = process.env.NEXT_PUBLIC_E2E === "1";
const E2E_TOKEN_KEY = "e2e-session-token";
let client: SupabaseClient | null = null;

export function getSupabase(): SupabaseClient {
  client ??= createBrowserClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL ?? "",
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ?? "",
  );
  return client;
}

export function setE2EToken(token: string) {
  localStorage.setItem(E2E_TOKEN_KEY, token);
}

function subscribeStorage(cb: () => void) {
  window.addEventListener("storage", cb);
  return () => window.removeEventListener("storage", cb);
}

type Session = { token: string | null; ready: boolean };

/** Supabase access token for the signed-in console user, or null. */
export function useSession(): Session {
  const e2eToken = useSyncExternalStore(
    subscribeStorage,
    () => localStorage.getItem(E2E_TOKEN_KEY),
    () => undefined,
  );
  const [session, setSession] = useState<Session>({ token: null, ready: false });
  useEffect(() => {
    if (E2E) return;
    const sb = getSupabase();
    sb.auth
      .getSession()
      .then(({ data }) => setSession({ token: data.session?.access_token ?? null, ready: true }));
    const { data } = sb.auth.onAuthStateChange((_event, s) =>
      setSession({ token: s?.access_token ?? null, ready: true }),
    );
    return () => data.subscription.unsubscribe();
  }, []);
  if (E2E) return { token: e2eToken ?? null, ready: e2eToken !== undefined };
  return session;
}
