import type { Settings } from "./types";

// DECISION: escalate ranks with remove; an unknown action ranks as flag.
export const ACTION_RANK: Record<string, number> = { allow: 0, flag: 1, limit: 2, remove: 3, escalate: 3 };
const THRESHOLD: Record<Settings["sensitivity"], number> = { flag: 1, limit: 2, remove: 3 };

export function shouldBlur(action: string, languageDetected: string, s: Settings): boolean {
  const rank = ACTION_RANK[action] ?? 1;
  return rank >= THRESHOLD[s.sensitivity] && (s.languages as string[]).includes(languageDetected);
}
