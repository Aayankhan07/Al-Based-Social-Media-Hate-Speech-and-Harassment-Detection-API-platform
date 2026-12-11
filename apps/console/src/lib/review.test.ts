import { describe, expect, it } from "vitest";
import { decisionBody, formatKappa, retrainProgress } from "./review";
import type { ReviewStats } from "./types";

describe("decisionBody", () => {
  it("sends only the action for agree and skip", () => {
    expect(decisionBody("agree")).toEqual({ action: "agree" });
    expect(decisionBody("skip", "hate", ["religion"], "  ")).toEqual({ action: "skip" });
  });
  it("requires a label to overturn", () => {
    expect(() => decisionBody("overturn")).toThrow("Choose a label");
  });
  it("keeps target groups only for hate and trims the note", () => {
    expect(decisionBody("overturn", "neutral", ["religion"], " sarcasm ")).toEqual({
      action: "overturn",
      label: "neutral",
      target_groups: [],
      note: "sarcasm",
    });
    expect(decisionBody("overturn", "hate", ["religion"])).toEqual({
      action: "overturn",
      label: "hate",
      target_groups: ["religion"],
    });
  });
});

it("formats kappa", () => {
  expect(formatKappa(null, 0)).toBe("κ not available yet (0 double-reviewed)");
  expect(formatKappa(0.6234, 31)).toBe("κ 0.62 (n = 31)");
});

it("reports retrain progress", () => {
  const s = { reviewed_since_last_model: 120, retrain_threshold: 300 } as ReviewStats;
  expect(retrainProgress(s)).toEqual({
    text: "120 / 300 reviewed since the last model",
    ready: false,
  });
  expect(retrainProgress({ ...s, reviewed_since_last_model: 300 }).ready).toBe(true);
});
