import { afterEach, describe, expect, it, vi } from "vitest";
import { apiFetch, ApiProblem } from "./api";

afterEach(() => vi.unstubAllGlobals());

describe("apiFetch", () => {
  it("throws ApiProblem on problem+json", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({
              type: "x/rate_limited",
              title: "Rate limit exceeded",
              status: 429,
              detail: "d",
              instance: "/v1/x",
              request_id: "req_1",
            }),
            { status: 429, headers: { "content-type": "application/problem+json" } },
          ),
      ),
    );
    const err = (await apiFetch("/v1/x", {}, "tok").catch((e: unknown) => e)) as ApiProblem;
    expect(err).toBeInstanceOf(ApiProblem);
    expect(err.problem.request_id).toBe("req_1");
  });

  it("returns json and sends bearer", async () => {
    const f = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ ok: 1 }), { status: 200 }));
    vi.stubGlobal("fetch", f);
    expect(await apiFetch("/v1/x", {}, "tok")).toEqual({ ok: 1 });
    expect((f.mock.calls[0][1] as RequestInit).headers).toMatchObject({ Authorization: "Bearer tok" });
  });

  it("returns undefined on 204", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));
    expect(await apiFetch("/v1/keys/k", { method: "DELETE" }, "tok")).toBeUndefined();
  });
});
