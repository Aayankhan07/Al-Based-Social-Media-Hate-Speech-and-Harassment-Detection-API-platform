import type { ModelVersion, ShadowReport } from "./types";

export type Transition = { to: "shadow" | "active" | "retired"; label: string };

/** Buttons to offer; the API (09 transitions table) has the final say. */
export function transitions(mv: ModelVersion, detectorHasActive: boolean): Transition[] {
  switch (mv.status) {
    case "candidate":
      return [
        { to: "shadow", label: "Start shadow" },
        ...(detectorHasActive ? [] : [{ to: "active" as const, label: "Activate" }]),
        { to: "retired", label: "Retire" },
      ];
    case "shadow":
      return [
        { to: "active", label: "Activate" },
        { to: "retired", label: "Retire" },
      ];
    case "retired":
      return mv.activated_at ? [{ to: "active", label: "Roll back to this" }] : [];
    default:
      return [];
  }
}

export function pct(x: number | null): string {
  return x === null ? "—" : `${(x * 100).toFixed(1)}%`;
}

export function gates(r: ShadowReport): { predictions: boolean; agreement: boolean } {
  return {
    predictions: r.n_predictions >= r.min_predictions,
    agreement: r.agreement !== null && r.agreement >= r.min_agreement,
  };
}

/** True when the only blocking reason is low agreement, which an override note can lift. */
export function needsOverrideOnly(reasons: string[]): boolean {
  return reasons.length === 1 && reasons[0].includes("override note");
}
