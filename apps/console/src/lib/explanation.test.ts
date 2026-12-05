import { afterEach, expect, it, vi } from "vitest";
import { waitForExplanation } from "./explanation";

afterEach(() => vi.unstubAllGlobals());

const reply = (status: string, method: string) =>
  new Response(
    JSON.stringify({
      request_id: "req_1",
      model_version: "v",
      status,
      explanation: { method, spans: method === "occlusion" ? [{ start: 0, end: 3, text: "bad", weight: 1 }] : [], normalized_text: null },
    }),
    { status: 200 },
  );

it("polls until the explanation is ready", async () => {
  const f = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(reply("pending", "pending"))
    .mockResolvedValueOnce(reply("pending", "pending"))
    .mockResolvedValueOnce(reply("ready", "occlusion"));
  vi.stubGlobal("fetch", f);
  const r = await waitForExplanation("req_1", "mk_test_x", { intervalMs: 1 });
  expect(r.status).toBe("ready");
  expect(r.explanation.spans[0].text).toBe("bad");
  expect(f).toHaveBeenCalledTimes(3);
  expect(String(f.mock.calls[0][0])).toContain("/v1/requests/req_1/explanation");
});

it("stops on failure and gives up after maxTries", async () => {
  vi.stubGlobal("fetch", vi.fn<typeof fetch>().mockResolvedValue(reply("failed", "failed")));
  expect((await waitForExplanation("req_1", "k", { intervalMs: 1 })).status).toBe("failed");
  vi.stubGlobal("fetch", vi.fn<typeof fetch>().mockImplementation(async () => reply("pending", "pending")));
  expect((await waitForExplanation("req_1", "k", { intervalMs: 1, maxTries: 3 })).status).toBe("pending");
});
