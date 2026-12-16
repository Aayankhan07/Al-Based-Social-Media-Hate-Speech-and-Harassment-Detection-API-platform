import { describe, expect, it } from "vitest";
import { describeResult, fileProblem, MAX_IMAGE_BYTES, type CheckResult } from "./check";

const base: CheckResult = {
  verdict: "safe",
  confidence: 0.973,
  language: "en",
  needs_person: false,
  words_read: null,
  model_version: "m",
};

describe("describeResult", () => {
  it("describes a safe text in plain words", () => {
    expect(describeResult(base)).toMatchObject({
      title: "Safe",
      tone: "safe",
      sure: 97,
      language: "English",
    });
  });

  it("names each kind of harmful content", () => {
    const title = (verdict: CheckResult["verdict"]) => describeResult({ ...base, verdict }).title;
    expect(title("hate")).toBe("Hate speech");
    expect(title("harassment")).toBe("Harassment");
    expect(title("offensive")).toBe("Offensive");
    expect(title("threat")).toBe("Threat");
  });

  it("shows no percentage when there is none", () => {
    expect(describeResult({ ...base, verdict: "threat", confidence: null }).sure).toBeNull();
  });

  it("never claims to be 100% sure", () => {
    expect(describeResult({ ...base, confidence: 0.9999 }).sure).toBe(99);
  });

  it("names the languages, and none when there were no words", () => {
    expect(describeResult({ ...base, language: "ur" }).language).toBe("Urdu");
    expect(describeResult({ ...base, language: "ur-Latn" }).language).toBe("Roman Urdu");
    expect(describeResult({ ...base, language: null }).language).toBeNull();
  });
});

describe("fileProblem", () => {
  it("accepts a normal image", () => {
    expect(fileProblem({ type: "image/png", size: 10 })).toBeNull();
  });
  it("refuses other files and big images", () => {
    expect(fileProblem({ type: "application/pdf", size: 10 })).toMatch(/PNG/);
    expect(fileProblem({ type: "image/png", size: MAX_IMAGE_BYTES + 1 })).toMatch(/5 MB/);
  });
});
