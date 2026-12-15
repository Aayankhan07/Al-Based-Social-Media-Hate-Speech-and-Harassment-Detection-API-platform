export type Lang = "en" | "ur" | "ur-Latn";
export const LANGS: Lang[] = ["en", "ur", "ur-Latn"];
export type Sensitivity = "flag" | "limit" | "remove";
export type Settings = { apiBase: string; apiKey: string; sensitivity: Sensitivity; languages: Lang[] };

export type Span = { start: number; end: number; text: string; weight: number };
export type Decision = { label: string; severity: string; recommended_action: string; confidence: number };
export type Explanation = { method: string; spans: Span[] };
export type TextResult = {
  request_id: string;
  model_version: string;
  language_detected: string;
  decision: Decision;
  explanation: Explanation;
};
export type ThreadMessageIn = { id: string; author_id: string; text: string; reply_to: string | null };
export type ThreadResult = {
  request_id: string;
  model_version: string;
  messages: { id: string; language_detected: string; decision: Decision; explanation: Explanation }[];
};

export type Verdict = {
  blur: boolean;
  label: string;
  severity: string;
  action: string;
  requestId: string;
  spans: Span[];
  explainable: boolean;
};
export type ModerateItem = { id: string; text: string };
export type Msg =
  | { type: "moderate"; items: ModerateItem[] }
  | { type: "moderate_thread"; messages: ThreadMessageIn[] }
  | { type: "explain"; requestId: string }
  | { type: "ready" };
// retry: ids whose request ended in a 429 (rate limited); the content script tries them again later.
export type ModerateReply = { verdicts: Record<string, Verdict>; error?: string; retry?: string[] };
export type ReadyReply = { ready: boolean };
export type ExplainReply = { explanation: Explanation | null; error?: string };
