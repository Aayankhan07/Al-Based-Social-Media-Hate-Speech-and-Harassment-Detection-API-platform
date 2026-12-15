import { describe, expect, it } from "vitest";
import { originPattern, validateSettings } from "./settings";

const KEY = "mk_test_" + "a".repeat(32);

describe("validateSettings", () => {
  it("accepts a complete https configuration and trims the trailing slash", () => {
    const r = validateSettings({ apiBase: "https://api.example.org/", apiKey: KEY, sensitivity: "limit", languages: ["en", "ur"] });
    expect(r).toEqual({ ok: true, settings: { apiBase: "https://api.example.org", apiKey: KEY, sensitivity: "limit", languages: ["en", "ur"] } });
  });

  it("allows http only for localhost", () => {
    expect(validateSettings({ apiBase: "http://localhost:8000", apiKey: KEY, sensitivity: "flag", languages: ["en"] }).ok).toBe(true);
    expect(validateSettings({ apiBase: "http://api.example.org", apiKey: KEY, sensitivity: "flag", languages: ["en"] }).ok).toBe(false);
  });

  it("lists every problem", () => {
    const r = validateSettings({ apiBase: "nope", apiKey: "sk-123", sensitivity: undefined, languages: [] });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.errors).toHaveLength(4);
  });
});

describe("originPattern", () => {
  it("drops the port so Chrome matches any port on that host", () => {
    expect(originPattern("http://localhost:8000")).toBe("http://localhost/*");
    expect(originPattern("https://api.example.org/base")).toBe("https://api.example.org/*");
  });
});

describe("validateSettings key trimming", () => {
  it("trims the key before validating and storing", () => {
    const key = `mk_test_${"a".repeat(32)}`;
    const r = validateSettings({ apiBase: "https://api.example.org", apiKey: `  ${key}\n`, sensitivity: "flag", languages: ["en"] });
    expect(r.ok && r.settings.apiKey).toBe(key);
  });
});
