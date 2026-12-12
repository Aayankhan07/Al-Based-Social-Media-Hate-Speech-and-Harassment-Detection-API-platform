import http from "k6/http";
import { check } from "k6";

// One user, sequential requests: measures per-thread latency (spec 14: p95 < 1.5 s for 50).
export const options = {
  vus: 1,
  iterations: Number(__ENV.ITERATIONS || 100),
  thresholds: { http_req_duration: ["p(95)<1500"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const N = Number(__ENV.MESSAGES || 50);
const texts = open("./samples.txt").split("\n").filter(Boolean);

function thread() {
  const msgs = [];
  for (let i = 0; i < N; i++) {
    msgs.push({
      id: `m${i + 1}`,
      author_id: `u${(i % 5) + 1}`,
      text: texts[Math.floor(Math.random() * texts.length)],
      reply_to: i > 0 && Math.random() < 0.5 ? `m${1 + Math.floor(Math.random() * i)}` : null,
      timestamp: null,
    });
  }
  return msgs;
}

export default function () {
  const res = http.post(`${BASE}/v1/moderate/thread`, JSON.stringify({ messages: thread() }), {
    headers: { "content-type": "application/json", Authorization: `Bearer ${KEY}` },
  });
  check(res, {
    "200": (r) => r.status === 200,
    "has model_version": (r) => r.status === 200 && r.json("model_version") !== undefined,
    "all messages": (r) => r.status === 200 && r.json("messages").length === N,
  });
}

export function handleSummary(data) {
  return { [__ENV.SUMMARY_PATH || "infra/k6/results/latest-thread.json"]: JSON.stringify(data, null, 2) };
}
