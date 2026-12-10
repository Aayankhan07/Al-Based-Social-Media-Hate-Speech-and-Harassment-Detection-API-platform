import http from "k6/http";
import { check } from "k6";

// One user, sequential requests: measures per-image latency, not throughput.
export const options = {
  vus: 1,
  iterations: Number(__ENV.ITERATIONS || 100),
  thresholds: { http_req_duration: ["p(95)<2000"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const paths = (__ENV.IMAGES || "").split(",").filter(Boolean);
if (paths.length === 0) {
  throw new Error("set IMAGES=comma,separated,paths (absolute, or relative to infra/k6/)");
}
const files = paths.map((p) => open(p, "b"));

export default function () {
  const data = files[Math.floor(Math.random() * files.length)];
  const res = http.post(
    `${BASE}/v1/moderate/image`,
    { image: http.file(data, "meme.jpg", "image/jpeg") },
    { headers: { Authorization: `Bearer ${KEY}` } },
  );
  check(res, { "200": (r) => r.status === 200, "has model_version": (r) => r.status === 200 && r.json("model_version") !== undefined });
}

export function handleSummary(data) {
  return { [__ENV.SUMMARY_PATH || "infra/k6/results/latest-image.json"]: JSON.stringify(data, null, 2) };
}
