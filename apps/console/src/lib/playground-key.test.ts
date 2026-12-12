import { afterEach, expect, it, vi } from "vitest";
import { PLAYGROUND_KEY_NAME, ensurePlaygroundKey } from "./playground-key";

afterEach(() => vi.unstubAllGlobals());

function memoryStorage(init: Record<string, string> = {}) {
  const m = new Map(Object.entries(init));
  return {
    getItem: (k: string) => m.get(k) ?? null,
    setItem: (k: string, v: string) => void m.set(k, v),
    removeItem: (k: string) => void m.delete(k),
    dump: () => Object.fromEntries(m),
  };
}

const key = (
  id: string,
  prefix: string,
  revoked: string | null = null,
  name = PLAYGROUND_KEY_NAME,
) => ({
  id,
  name,
  prefix,
  environment: "test",
  created_at: "2026-12-12T00:00:00Z",
  revoked_at: revoked,
});

function api(routes: Record<string, unknown>) {
  const calls: { method: string; path: string; body?: unknown }[] = [];
  const f = vi.fn<typeof fetch>(async (url, init) => {
    const path = new URL(String(url)).pathname;
    const method = init?.method ?? "GET";
    calls.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    const res = routes[`${method} ${path}`];
    if (res === undefined) return new Response(null, { status: 204 });
    return new Response(JSON.stringify(res), { status: method === "POST" ? 201 : 200 });
  });
  vi.stubGlobal("fetch", f);
  return calls;
}

it("reuses the stored key while it is still active", async () => {
  const store = memoryStorage({ "playground-key:u1": "mk_test_abcd1234secret" });
  const calls = api({ "GET /v1/keys": [key("k1", "mk_test_abcd1234")] });
  expect(await ensurePlaygroundKey("tok", "u1", store)).toBe("mk_test_abcd1234secret");
  expect(calls.map((c) => `${c.method} ${c.path}`)).toEqual(["GET /v1/keys"]);
});

it("creates a test key, stores it, and revokes old playground keys when none is usable", async () => {
  const store = memoryStorage({ "playground-key:u1": "mk_test_gone0000secret" });
  const calls = api({
    "GET /v1/keys": [
      key("old", "mk_test_gone0000", "2026-12-11T00:00:00Z"),
      key("stale", "mk_test_lost1111"),
      key("mine", "mk_live_user2222", null, "my app"),
    ],
    "POST /v1/keys": {
      id: "new",
      name: PLAYGROUND_KEY_NAME,
      prefix: "mk_test_new33333",
      key: "mk_test_new33333secret",
      created_at: "x",
    },
  });
  expect(await ensurePlaygroundKey("tok", "u1", store)).toBe("mk_test_new33333secret");
  expect(calls.map((c) => `${c.method} ${c.path}`)).toEqual([
    "GET /v1/keys",
    "DELETE /v1/keys/stale",
    "POST /v1/keys",
  ]);
  expect(calls[2].body).toEqual({ name: PLAYGROUND_KEY_NAME, environment: "test" });
  expect(store.dump()).toEqual({ "playground-key:u1": "mk_test_new33333secret" });
});

it("keeps one stored key per signed-in user", async () => {
  const store = memoryStorage({ "playground-key:u1": "mk_test_abcd1234secret" });
  api({
    "GET /v1/keys": [],
    "POST /v1/keys": {
      id: "n",
      name: PLAYGROUND_KEY_NAME,
      prefix: "mk_test_u2u2u2u2",
      key: "mk_test_u2u2u2u2secret",
      created_at: "x",
    },
  });
  expect(await ensurePlaygroundKey("tok", "u2", store)).toBe("mk_test_u2u2u2u2secret");
  expect(store.dump()["playground-key:u1"]).toBe("mk_test_abcd1234secret");
});
