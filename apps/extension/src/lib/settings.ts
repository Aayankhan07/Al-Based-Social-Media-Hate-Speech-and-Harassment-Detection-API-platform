import { LANGS, type Lang, type Sensitivity, type Settings } from "./types";

export const DEFAULTS: Settings = { apiBase: "", apiKey: "", sensitivity: "flag", languages: [...LANGS] };
const KEY = /^mk_(live|test)_[A-Za-z0-9]{32}$/;
const SENSITIVITIES: Sensitivity[] = ["flag", "limit", "remove"];

export function validateSettings(
  raw: Partial<Settings>,
): { ok: true; settings: Settings } | { ok: false; errors: string[] } {
  const errors: string[] = [];
  let apiBase = "";
  try {
    const u = new URL((raw.apiBase ?? "").trim());
    const local = u.hostname === "localhost" || u.hostname === "127.0.0.1";
    // DECISION: https only, except a local API during development.
    if (!(u.protocol === "https:" || (local && u.protocol === "http:"))) {
      errors.push("API URL must use https (http is allowed only for localhost).");
    }
    apiBase = u.origin + u.pathname.replace(/\/+$/, "");
  } catch {
    errors.push("API URL is not a valid URL.");
  }
  const apiKey = (raw.apiKey ?? "").trim();
  if (!KEY.test(apiKey)) {
    errors.push("API key must look like mk_live_… or mk_test_… with 32 characters after the prefix.");
  }
  if (!SENSITIVITIES.includes(raw.sensitivity as Sensitivity)) errors.push("Choose a sensitivity.");
  const languages = (raw.languages ?? []).filter((l): l is Lang => LANGS.includes(l as Lang));
  if (!languages.length) errors.push("Choose at least one language.");
  if (errors.length) return { ok: false, errors };
  return { ok: true, settings: { apiBase, apiKey, sensitivity: raw.sensitivity as Sensitivity, languages } };
}

/** Chrome host-permission pattern for the API; no port, so it matches any port on the host. */
export function originPattern(apiBase: string): string {
  const u = new URL(apiBase);
  return `${u.protocol}//${u.hostname}/*`;
}
