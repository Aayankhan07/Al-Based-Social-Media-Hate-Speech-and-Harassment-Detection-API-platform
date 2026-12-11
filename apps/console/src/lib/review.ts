import type { ReviewAction, ReviewStats } from "./types";

export const LABELS = ["hate", "offensive", "harassment", "neutral"] as const;
export const TARGET_GROUPS = [
  "religion",
  "ethnicity",
  "nationality",
  "gender",
  "sexual_orientation",
  "disability",
  "caste",
  "political",
  "other",
] as const;

export type DecisionBody = {
  action: ReviewAction;
  label?: string;
  target_groups?: string[];
  note?: string;
};

/** Body for POST /v1/review/{id}/decision. Target groups only accompany hate (spec 02). */
export function decisionBody(
  action: ReviewAction,
  label?: string,
  targets: string[] = [],
  note = "",
): DecisionBody {
  if (action === "skip") return { action };
  if (action === "overturn" && !label) throw new Error("Choose a label to overturn");
  const body: DecisionBody = { action };
  if (action === "overturn") {
    body.label = label;
    body.target_groups = label === "hate" ? targets : [];
  }
  if (note.trim()) body.note = note.trim();
  return body;
}

export function formatKappa(kappa: number | null, n: number): string {
  return kappa === null
    ? `κ not available yet (${n} double-reviewed)`
    : `κ ${kappa.toFixed(2)} (n = ${n})`;
}

export function retrainProgress(s: ReviewStats): { text: string; ready: boolean } {
  return {
    text: `${s.reviewed_since_last_model} / ${s.retrain_threshold} reviewed since the last model`,
    ready: s.reviewed_since_last_model >= s.retrain_threshold,
  };
}
