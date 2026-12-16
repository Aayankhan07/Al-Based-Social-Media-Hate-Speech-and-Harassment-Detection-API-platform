export type Strictness = "low" | "medium" | "high";

export type KeyOut = {
  id: string;
  name: string;
  prefix: string;
  environment: "live" | "test";
  created_at: string;
  revoked_at: string | null;
  // Optional: an API older than the key rules does not send them.
  strictness?: Strictness;
  block_words?: string[];
  allow_words?: string[];
};

export type KeyCreated = {
  id: string;
  name: string;
  prefix: string;
  key: string;
  created_at: string;
};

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
  rules_applied?: string[];
  matched_words?: string[];
};

export type TextModerationResponse = {
  request_id: string;
  model_version: string;
  language_detected: string;
  decision: Decision;
  explanation: Explanation;
  warning?: string | null;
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

export type Usage = {
  key_prefix: string;
  from: string;
  to: string;
  days: UsageDay[];
  total: number;
};

export type Role = "developer" | "reviewer" | "admin";

export type Me = { id: string; email: string; role: Role };

export type ReviewAction = "agree" | "overturn" | "skip";

export type ReviewItem = {
  id: string;
  request_id: string;
  reason: string;
  status: string;
  stage: "first" | "second";
  created_at: string | null;
  endpoint: string;
  model_version: string;
  language_detected: string;
  input_text: string | null;
  decision: Decision;
  explanation: Explanation;
  feedback: {
    correct_label: string;
    correct_target_groups: string[] | null;
    note: string | null;
  } | null;
};

export type ReviewStats = {
  pending: number;
  awaiting_second: number;
  agreed: number;
  overturned: number;
  skipped: number;
  reviewed_since_last_model: number;
  retrain_threshold: number;
  kappa: number | null;
  kappa_n: number;
};

export type ModelStatus = "candidate" | "shadow" | "active" | "retired";

export type ModelVersion = {
  id: string;
  detector: string;
  version: string;
  artifact_uri: string;
  status: ModelStatus;
  metrics: Record<string, unknown>;
  training_data_hash: string;
  created_at: string | null;
  activated_at: string | null;
  retired_at: string | null;
};

export type ShadowReport = {
  version: string;
  detector: string;
  status: ModelStatus;
  n_predictions: number;
  agreement: number | null;
  label_distribution: { shadow: Record<string, number>; active: Record<string, number> };
  latency_ms: Record<
    "shadow_model_p50" | "shadow_model_p95" | "active_request_p50" | "active_request_p95",
    number | null
  >;
  review: { n: number; shadow_accuracy: number | null; active_accuracy: number | null };
  min_predictions: number;
  min_agreement: number;
};

export type ThreadMessageIn = {
  id: string;
  author_id: string;
  text: string;
  reply_to: string | null;
  timestamp?: string | null;
};

export type ThreadAuthor = { author_id: string; score: number; message_ids: string[] };

export type ThreadEdge = {
  source: string;
  target: string;
  weight: number;
  count: number;
  message_ids: string[];
};

export type ThreadPattern = "none" | "single_incident" | "repeated_targeting" | "pile_on";

export type ThreadModerationResponse = {
  request_id: string;
  model_version: string;
  messages: {
    id: string;
    language_detected: string;
    decision: Decision;
    explanation: Explanation;
  }[];
  thread: {
    harassment_score: number;
    severity: string;
    recommended_action: string;
    targets: ThreadAuthor[];
    offenders: ThreadAuthor[];
    pattern: ThreadPattern;
    edges: ThreadEdge[];
  };
  latency_ms: number;
  created_at: string;
};
