import { fillForm, readForm } from "./lib/options-form";
import { DEFAULTS, originPattern, validateSettings } from "./lib/settings";
import type { Settings } from "./lib/types";

const form = document.querySelector<HTMLFormElement>("#options")!;
const status = document.querySelector<HTMLElement>("#status")!;

chrome.storage.local.get(null).then((stored) => fillForm(form, { ...DEFAULTS, ...(stored as Partial<Settings>) }));

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const v = validateSettings(readForm(form));
  if (!v.ok) {
    status.textContent = v.errors.join(" ");
    return;
  }
  const granted = await chrome.permissions.request({ origins: [originPattern(v.settings.apiBase)] });
  if (!granted) {
    status.textContent = "The extension needs permission to reach the API URL to work.";
    return;
  }
  await chrome.storage.local.set(v.settings);
  status.textContent = "Saved. Reload the YouTube tab.";
});
