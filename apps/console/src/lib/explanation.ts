import { apiFetch } from "./api";
import type { Explanation } from "./types";

export type ExplanationStatus = {
  request_id: string;
  model_version: string;
  status: "pending" | "ready" | "failed";
  explanation: Explanation;
};

/** Poll GET /v1/requests/{id}/explanation until it is ready or failed (or tries run out). */
export async function waitForExplanation(
  requestId: string,
  apiKey: string,
  { intervalMs = 700, maxTries = 30 }: { intervalMs?: number; maxTries?: number } = {},
): Promise<ExplanationStatus> {
  let last: ExplanationStatus | undefined;
  for (let i = 0; i < maxTries; i++) {
    last = await apiFetch<ExplanationStatus>(`/v1/requests/${requestId}/explanation`, {}, apiKey);
    if (last.status !== "pending") return last;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return last!;
}
