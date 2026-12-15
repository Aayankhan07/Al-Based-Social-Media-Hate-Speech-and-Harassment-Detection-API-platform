export const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;
export const LANGUAGES = ["en", "ur", "ur-Latn"] as const;
export const SYSTEMS = ["ours", "baseline", "detoxify", "llama_guard_3", "shieldgemma"] as const;
export const SYSTEM_NAMES: Record<string, string> = {
  ours: "Ours (XLM-R, active version)",
  baseline: "Our baseline (TF-IDF + LR)",
  detoxify: "Detoxify (unbiased)",
  llama_guard_3: "Llama Guard 3 8B",
  shieldgemma: "ShieldGemma 2B",
};

type F1Block = { macro_f1?: number; accuracy?: number; n?: number };
type Attack = {
  n: number;
  acc_original?: number;
  acc_perturbed?: number;
  drop_points?: number;
  label_kept?: number;
};

export type BenchmarkSystem = {
  system: string;
  version?: string;
  hardware?: string;
  macro_f1?: Record<string, number>;
  identity_fpr?: number | null;
  adversarial_mean_drop?: number | null;
  latency_ms?: { median: number | null; n: number };
  cost_per_1k_usd?: number | null;
  label_mapping?: string;
  subset?: string | null;
  n_items?: number;
  n_items_total?: number;
};

export type Benchmark = {
  date: string;
  systems?: Record<string, BenchmarkSystem>;
  missing?: string[];
  caveat?: string;
};

// Every block is optional: a version may have been evaluated only in part (the image detector, for example).
export type ModelMetrics = {
  version?: string;
  overall?: F1Block;
  per_language?: Record<string, F1Block>;
  per_dataset?: Record<string, F1Block>;
  confusion?: number[][];
  latency_cpu_ms?: { p50: number; p95: number };
  quantized?: boolean;
  robustness?: {
    attacks?: Record<string, Attack>;
    mean_drop_points?: number;
    max_drop_points?: number;
    max_drop_attack?: string | null;
    passed?: boolean;
  };
  bias?: {
    templates?: {
      fpr_overall?: number;
      per_group?: Record<string, { n: number; fpr: number }>;
      max_group_fpr?: number;
      max_group?: string;
      passed?: boolean;
    };
  };
  benchmark?: Benchmark;
};

export type ActiveModel = {
  detector: string;
  model_version: string;
  activated_at: string | null;
  metrics: ModelMetrics;
};
export type ActiveModels = { models: ActiveModel[] };

const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const obj = <T extends object>(x: unknown): T =>
  x && typeof x === "object" && !Array.isArray(x) ? (x as T) : ({} as T);

export function fmt(x: number | null | undefined, digits = 2): string {
  return isNum(x) ? x.toFixed(digits) : "pending";
}

export function pct(x: number | null | undefined): string {
  return isNum(x) ? `${(x * 100).toFixed(1)}%` : "pending";
}

export function languageRows(m: ModelMetrics) {
  const per = obj<Record<string, F1Block>>(m?.per_language);
  const known: string[] = LANGUAGES.filter((l) => per[l]);
  const others = Object.keys(per)
    .filter((k) => !known.includes(k))
    .sort();
  return [...known, ...others].map((k) => ({
    language: k,
    macroF1: fmt(per[k]?.macro_f1),
    n: isNum(per[k]?.n) ? per[k].n! : null,
  }));
}

/** The overall macro-F1 row; null when it was not measured. Independent of per_language. */
export function overallRow(m: ModelMetrics): { macroF1: string; n: number | null } | null {
  const o = obj<F1Block>(m?.overall);
  if (!isNum(o.macro_f1)) return null;
  return { macroF1: fmt(o.macro_f1), n: isNum(o.n) ? o.n : null };
}

export function confusionRows(m: ModelMetrics) {
  const c = m?.confusion;
  if (!Array.isArray(c)) return [];
  return c.filter(Array.isArray).map((cells, i) => ({ label: LABELS[i] ?? `#${i}`, cells }));
}

export function robustnessRows(m: ModelMetrics) {
  return Object.entries(obj<Record<string, Attack>>(m?.robustness?.attacks))
    .filter(([, a]) => isNum(a?.n) && a.n > 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([attack, a]) => ({
      attack,
      n: a.n,
      drop: fmt(a.drop_points, 1),
      kept: pct(a.label_kept),
    }));
}

export function biasRows(m: ModelMetrics) {
  return Object.entries(
    obj<Record<string, { n: number; fpr: number }>>(m?.bias?.templates?.per_group),
  ).map(([group, g]) => ({ group, n: g?.n ?? null, fpr: pct(g?.fpr) }));
}

function systemsOf(m: ModelMetrics): Record<string, BenchmarkSystem> {
  return obj<Record<string, BenchmarkSystem>>(m?.benchmark?.systems);
}

export function benchmarkRows(m: ModelMetrics) {
  const systems = systemsOf(m);
  return SYSTEMS.map((key) => {
    const s = obj<BenchmarkSystem>(systems[key]);
    const f1 = obj<Record<string, number>>(s.macro_f1);
    const cost = s.cost_per_1k_usd;
    return {
      key,
      system: SYSTEM_NAMES[key],
      overall: fmt(f1.overall),
      en: fmt(f1.en),
      ur: fmt(f1.ur),
      urLatn: fmt(f1["ur-Latn"]),
      identityFpr: pct(s.identity_fpr),
      advDrop: fmt(s.adversarial_mean_drop, 1),
      latency: fmt(s.latency_ms?.median, 0),
      cost: isNum(cost) ? `$${cost.toFixed(4)}` : "pending",
      hardware: s.hardware || "pending",
      items: isNum(s.n_items)
        ? isNum(s.n_items_total)
          ? `${s.n_items} of ${s.n_items_total}`
          : `${s.n_items}`
        : "pending",
    };
  });
}

/** One line per system that was run on a subset of the benchmark items. */
export function subsetNote(m: ModelMetrics): string[] {
  const systems = systemsOf(m);
  return SYSTEMS.flatMap((key) => {
    const s = systems[key];
    if (!s || !s.subset) return [];
    const count =
      isNum(s.n_items) && isNum(s.n_items_total)
        ? `, ${s.n_items} of ${s.n_items_total} items`
        : "";
    return [`${SYSTEM_NAMES[key]}: subset (${s.subset})${count}`];
  });
}
