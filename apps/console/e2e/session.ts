import { createHmac } from "node:crypto";
import type { Page } from "@playwright/test";

const b64 = (v: object | Buffer) =>
  (Buffer.isBuffer(v) ? v : Buffer.from(JSON.stringify(v))).toString("base64url");

/** HS256 JWT shaped like a Supabase access token, signed with the API's test secret. */
export function testJwt(sub = "u_e2e", email = `${sub}@example.com`): string {
  const head = b64({ alg: "HS256", typ: "JWT" });
  const body = b64({ sub, email, aud: "authenticated", exp: Math.floor(Date.now() / 1000) + 3600 });
  const sig = createHmac("sha256", "test-secret").update(`${head}.${body}`).digest();
  return `${head}.${body}.${b64(sig)}`;
}

export async function signIn(page: Page, next = "/keys", sub?: string) {
  await page.goto(`/e2e/session?token=${testJwt(sub)}&next=${encodeURIComponent(next)}`);
  await page.waitForURL(`**${next}`);
}
