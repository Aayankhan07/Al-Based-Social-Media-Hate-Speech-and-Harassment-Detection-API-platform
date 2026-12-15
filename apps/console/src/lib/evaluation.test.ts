import { describe, expect, it } from "vitest";
import {
  benchmarkRows,
  biasRows,
  confusionRows,
  fmt,
  languageRows,
  overallRow,
  pct,
  robustnessRows,
  subsetNote,
  type ModelMetrics,
} from "./evaluation";

// Fixture values for rendering only; not results.
const M: ModelMetrics = {
  overall: { macro_f1: 0.7, n: 10 },
  per_language: {
    "ur-Latn": { macro_f1: 0.55, n: 3 },
    en: { macro_f1: 0.61, n: 4 },
    xx: { macro_f1: 0.1, n: 1 },
  },
  confusion: [
    [3, 1, 0, 0],
    [0, 2, 0, 0],
    [0, 0, 1, 0],
    [1, 0, 0, 4],
  ],
  robustness: {
    attacks: {
      zero_width: { n: 4, drop_points: 2.5, label_kept: 0.9 },
      homoglyph: { n: 0 },
      leet: { n: 5, drop_points: 10, label_kept: 0.75 },
    },
    mean_drop_points: 6.25,
    max_drop_points: 10,
    max_drop_attack: "leet",
    passed: true,
  },
  bias: {
    templates: {
      fpr_overall: 0.02,
      per_group: { religion: { n: 40, fpr: 0.05 } },
      max_group_fpr: 0.05,
      max_group: "religion",
      passed: true,
    },
  },
  benchmark: {
    date: "2026-12-10",
    systems: {
      ours: {
        system: "ours",
        hardware: "laptop CPU",
        macro_f1: { overall: 0.7, en: 0.61, ur: 0.5, "ur-Latn": 0.55 },
        identity_fpr: 0.02,
        adversarial_mean_drop: 6.25,
        latency_ms: { median: 18.2, n: 100 },
        cost_per_1k_usd: null,
      },
    },
  },
};

describe("evaluation rows", () => {
  it("formats missing values as pending", () => {
    expect(fmt(undefined)).toBe("pending");
    expect(fmt(null)).toBe("pending");
    expect(fmt(0.6123)).toBe("0.61");
    expect(pct(0.05)).toBe("5.0%");
    expect(pct(undefined)).toBe("pending");
  });

  it("orders languages en, ur, ur-Latn, then others", () => {
    expect(languageRows(M).map((r) => r.language)).toEqual(["en", "ur-Latn", "xx"]);
    expect(languageRows(M)[0]).toEqual({ language: "en", macroF1: "0.61", n: 4 });
    expect(languageRows({})).toEqual([]);
  });

  it("labels confusion rows", () => {
    expect(confusionRows(M)[3]).toEqual({ label: "neutral", cells: [1, 0, 0, 4] });
  });

  it("keeps attacks that measured something, sorted", () => {
    expect(robustnessRows(M)).toEqual([
      { attack: "leet", n: 5, drop: "10.0", kept: "75.0%" },
      { attack: "zero_width", n: 4, drop: "2.5", kept: "90.0%" },
    ]);
  });

  it("lists bias per group", () => {
    expect(biasRows(M)).toEqual([{ group: "religion", n: 40, fpr: "5.0%" }]);
  });

  it("has a row for every system, pending when not run", () => {
    const rows = benchmarkRows(M);
    expect(rows.map((r) => r.key)).toEqual([
      "ours",
      "baseline",
      "detoxify",
      "llama_guard_3",
      "shieldgemma",
    ]);
    expect(rows[0]).toMatchObject({
      overall: "0.70",
      urLatn: "0.55",
      identityFpr: "2.0%",
      latency: "18",
      cost: "pending",
    });
    expect(rows[3]).toMatchObject({
      system: "Llama Guard 3 8B",
      overall: "pending",
      hardware: "pending",
    });
  });

  it("says when a system was run on a subset", () => {
    expect(subsetNote(M)).toEqual([]);
    const sub: ModelMetrics = {
      benchmark: {
        date: "x",
        systems: {
          ours: {
            ...M.benchmark!.systems!.ours,
            subset: "stratified sample",
            n_items: 100,
            n_items_total: 900,
          },
        },
      },
    };
    expect(subsetNote(sub)).toEqual([
      "Ours (XLM-R, active version): subset (stratified sample), 100 of 900 items",
    ]);
    expect(benchmarkRows(sub)[0].items).toBe("100 of 900");
    expect(benchmarkRows(M)[0].items).toBe("pending");
  });

  it("has an overall row even when per_language is empty", () => {
    const m = { overall: { macro_f1: 0.71234, n: 40 }, per_language: {} } as ModelMetrics;
    expect(languageRows(m)).toEqual([]);
    expect(overallRow(m)).toEqual({ macroF1: "0.71", n: 40 });
    expect(overallRow({ overall: {} } as ModelMetrics)).toBeNull();
    expect(overallRow({} as ModelMetrics)).toBeNull();
    expect(overallRow(null as unknown as ModelMetrics)).toBeNull();
  });

  it("never throws on partial or malformed metrics", () => {
    const bad = {
      overall: {},
      per_language: { en: {} },
      confusion: "nope",
      robustness: {},
      bias: { templates: {} },
      benchmark: { systems: null },
    } as unknown as ModelMetrics;
    expect(languageRows(bad)).toEqual([{ language: "en", macroF1: "pending", n: null }]);
    expect(confusionRows(bad)).toEqual([]);
    expect(robustnessRows(bad)).toEqual([]);
    expect(biasRows(bad)).toEqual([]);
    expect(benchmarkRows(bad)[0].overall).toBe("pending");
    expect(languageRows(null as unknown as ModelMetrics)).toEqual([]);
    expect(benchmarkRows(undefined as unknown as ModelMetrics)).toHaveLength(5);
  });
});
