import http from "k6/http";
import { check } from "k6";

export const options = {
  stages: [
    { duration: "1m", target: 50 },
    { duration: "3m", target: 50 },
    { duration: "30s", target: 0 },
  ],
  thresholds: { http_req_duration: ["p(95)<300"], http_req_failed: ["rate<0.01"] },
};
const BASE = __ENV.API_BASE_URL || "http://localhost:8000";
const KEY = __ENV.API_KEY;
const texts = open("./samples.txt").split("\n").filter(Boolean);

export default function () {
  const body = JSON.stringify({ text: texts[Math.floor(Math.random() * texts.length)] });
  const res = http.post(`${BASE}/v1/moderate/text`, body, {
    headers: { "content-type": "application/json", Authorization: `Bearer ${KEY}` },
  });
  check(res, {
    "200": (r) => r.status === 200,
    "has model_version": (r) => r.status === 200 && r.json("model_version") !== undefined,
  });
}

export function handleSummary(data) {
  const out = __ENV.SUMMARY_PATH || "infra/k6/results/latest.json";
  return { [out]: JSON.stringify(data, null, 2) };
}
