import { describe, expect, it } from "vitest";
import { shouldBlur } from "./policy";
import type { Settings } from "./types";

const s = (sensitivity: Settings["sensitivity"], languages: Settings["languages"] = ["en", "ur", "ur-Latn"]): Settings => ({
  apiBase: "https://api.example.org",
  apiKey: "k",
  sensitivity,
  languages,
});

describe("shouldBlur", () => {
  it("ranks actions allow < flag < limit < remove = escalate", () => {
    expect(shouldBlur("allow", "en", s("flag"))).toBe(false);
    expect(shouldBlur("flag", "en", s("flag"))).toBe(true);
    expect(shouldBlur("flag", "en", s("limit"))).toBe(false);
    expect(shouldBlur("limit", "en", s("limit"))).toBe(true);
    expect(shouldBlur("limit", "en", s("remove"))).toBe(false);
    expect(shouldBlur("escalate", "en", s("remove"))).toBe(true);
  });

  it("treats an unknown action as flag", () => {
    expect(shouldBlur("quarantine", "en", s("flag"))).toBe(true);
    expect(shouldBlur("quarantine", "en", s("limit"))).toBe(false);
  });

  it("only blurs chosen languages", () => {
    expect(shouldBlur("remove", "ur", s("flag", ["en"]))).toBe(false);
  });
});
