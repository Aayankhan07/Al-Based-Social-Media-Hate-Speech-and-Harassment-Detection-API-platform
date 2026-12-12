import { apiFetch } from "@/lib/api";
import type { KeyCreated, KeyOut } from "@/lib/types";

/** Name of the test key the console creates for the playground on the user's behalf. */
export const PLAYGROUND_KEY_NAME = "Playground (auto)";

type KeyStore = Pick<Storage, "getItem" | "setItem">;

/**
 * Returns a working API key for the playground without asking the user to paste one.
 * The raw key is only shown once by the API, so it is kept in browser storage per user.
 * If the stored key is gone or revoked, older playground keys are revoked and a new test
 * key is created, so at most one active playground key exists per user.
 */
export async function ensurePlaygroundKey(
  sessionToken: string,
  userId: string,
  store: KeyStore,
): Promise<string> {
  const slot = `playground-key:${userId}`;
  const stored = store.getItem(slot);
  const keys = await apiFetch<KeyOut[]>("/v1/keys", {}, sessionToken);
  const active = keys.filter((k) => k.revoked_at === null);
  if (stored && active.some((k) => stored.startsWith(k.prefix))) return stored;

  for (const k of active.filter((k) => k.name === PLAYGROUND_KEY_NAME)) {
    await apiFetch(`/v1/keys/${k.id}`, { method: "DELETE" }, sessionToken);
  }
  const created = await apiFetch<KeyCreated>(
    "/v1/keys",
    { method: "POST", body: JSON.stringify({ name: PLAYGROUND_KEY_NAME, environment: "test" }) },
    sessionToken,
  );
  store.setItem(slot, created.key);
  return created.key;
}
