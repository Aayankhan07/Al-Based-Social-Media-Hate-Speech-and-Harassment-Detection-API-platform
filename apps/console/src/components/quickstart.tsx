import { API_BASE } from "@/lib/api";

const BODY = `{"text": "you are all idiots", "language": "auto"}`;

export const SNIPPETS: [string, string][] = [
  [
    "curl",
    `curl -X POST ${API_BASE}/v1/moderate/text \\
  -H "Authorization: Bearer $MODERATION_API_KEY" \\
  -H "content-type: application/json" \\
  -d '${BODY}'`,
  ],
  [
    "Python",
    `import os, requests

r = requests.post(
    "${API_BASE}/v1/moderate/text",
    headers={"Authorization": f"Bearer {os.environ['MODERATION_API_KEY']}"},
    json={"text": "you are all idiots", "language": "auto"},
    timeout=10,
)
r.raise_for_status()
d = r.json()["decision"]
print(d["label"], d["confidence"], d["recommended_action"])`,
  ],
  [
    "JavaScript",
    `const res = await fetch("${API_BASE}/v1/moderate/text", {
  method: "POST",
  headers: {
    Authorization: \`Bearer \${process.env.MODERATION_API_KEY}\`,
    "content-type": "application/json",
  },
  body: JSON.stringify({ text: "you are all idiots", language: "auto" }),
});
const { decision } = await res.json();
console.log(decision.label, decision.recommended_action);`,
  ],
];

export function Quickstart() {
  return (
    <div className="space-y-4">
      {SNIPPETS.map(([lang, code]) => (
        <div key={lang}>
          <h3 className="mb-1 text-sm font-medium">{lang}</h3>
          <pre className="overflow-x-auto rounded-md bg-muted p-3 text-xs">{code}</pre>
        </div>
      ))}
    </div>
  );
}
