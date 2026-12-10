export type KeyOut = {
  id: string;
  name: string;
  prefix: string;
  environment: "live" | "test";
  created_at: string;
  revoked_at: string | null;
};

export type KeyCreated = { id: string; name: string; prefix: string; key: string; created_at: string };

export type Span = { start: number; end: number; text: string; weight: number };

export type Region = { x: number; y: number; w: number; h: number; weight: number };

export type Explanation = {
  method: "occlusion" | "none" | "pending" | "failed" | string;
  spans: Span[];
  normalized_text: string | null;
  regions: Region[];
};

export type Decision = {
  label: "hate" | "offensive" | "harassment" | "neutral";
  scores: Record<string, number>;
  confidence: number;
  target_groups: string[];
  policy_category: string;
  severity: string;
  recommended_action: string;
  needs_review: boolean;
};

export type TextModerationResponse = {
  request_id: string;
  model_version: string;
  language_detected: string;
  decision: Decision;
  explanation: Explanation;
  latency_ms: number;
  created_at: string;
};

export type ImageModerationResponse = TextModerationResponse & { ocr_text: string };

export type UsageDay = {
  date: string;
  requests: number;
  by_endpoint: Record<string, number>;
  by_label: Record<string, number>;
};

export type Usage = { key_prefix: string; from: string; to: string; days: UsageDay[]; total: number };
