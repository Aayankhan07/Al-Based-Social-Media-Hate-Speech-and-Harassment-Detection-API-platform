import { describe, expect, it } from "vitest";
import { gates, needsOverrideOnly, pct, transitions } from "./models";
import type { ModelVersion, ShadowReport } from "./types";

const mv = (status: ModelVersion["status"], activated_at: string | null = null) =>
  ({ status, activated_at }) as ModelVersion;

describe("transitions mirror the API rules", () => {
  it("candidate", () => {
    expect(transitions(mv("candidate"), true).map((t) => t.to)).toEqual(["shadow", "retired"]);
    expect(transitions(mv("candidate"), false).map((t) => t.to)).toEqual(["shadow", "active", "retired"]);
  });
  it("shadow, active, retired", () => {
    expect(transitions(mv("shadow"), true).map((t) => t.to)).toEqual(["active", "retired"]);
    expect(transitions(mv("active"), true)).toEqual([]);
    expect(transitions(mv("retired"), true)).toEqual([]);
    expect(transitions(mv("retired", "2026-12-01T00:00:00Z"), true)).toEqual([
      { to: "active", label: "Roll back to this" },
    ]);
  });
});

it("formats percentages", () => {
  expect(pct(null)).toBe("—");
  expect(pct(0.8512)).toBe("85.1%");
});

it("evaluates the shadow gates", () => {
  const r = { n_predictions: 1000, agreement: 0.85, min_predictions: 1000, min_agreement: 0.85 } as ShadowReport;
  expect(gates(r)).toEqual({ predictions: true, agreement: true });
  expect(gates({ ...r, n_predictions: 999, agreement: null })).toEqual({ predictions: false, agreement: false });
});

it("detects a block that only needs an override note", () => {
  expect(needsOverrideOnly(["agreement with active 80.0% is below 85%; give an override note to proceed"])).toBe(true);
  expect(needsOverrideOnly(["0 shadow predictions; need at least 1000", "agreement … override note"])).toBe(false);
});
