import { describe, expect, it, vi } from "vitest";
import { restrictStorage } from "./storage-access";

describe("restrictStorage", () => {
  it("limits storage.local to trusted contexts", async () => {
    const setAccessLevel = vi.fn().mockResolvedValue(undefined);
    expect(await restrictStorage({ storage: { local: { setAccessLevel } } })).toBe(true);
    expect(setAccessLevel).toHaveBeenCalledWith({ accessLevel: "TRUSTED_CONTEXTS" });
  });

  it("does nothing when the browser has no setAccessLevel", async () => {
    expect(await restrictStorage({ storage: { local: {} } })).toBe(false);
    expect(await restrictStorage({})).toBe(false);
  });

  it("does not throw when the call fails", async () => {
    const setAccessLevel = vi.fn().mockRejectedValue(new Error("nope"));
    expect(await restrictStorage({ storage: { local: { setAccessLevel } } })).toBe(false);
  });
});
