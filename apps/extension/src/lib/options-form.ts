import type { Lang, Sensitivity, Settings } from "./types";

export function readForm(form: HTMLFormElement): Partial<Settings> {
  const fd = new FormData(form);
  return {
    apiBase: String(fd.get("apiBase") ?? "").trim(),
    apiKey: String(fd.get("apiKey") ?? "").trim(),
    sensitivity: String(fd.get("sensitivity") ?? "") as Sensitivity,
    languages: fd.getAll("languages").map(String) as Lang[],
  };
}

export function fillForm(form: HTMLFormElement, s: Partial<Settings>): void {
  (form.elements.namedItem("apiBase") as HTMLInputElement).value = s.apiBase ?? "";
  (form.elements.namedItem("apiKey") as HTMLInputElement).value = s.apiKey ?? "";
  (form.elements.namedItem("sensitivity") as HTMLSelectElement).value = s.sensitivity ?? "flag";
  for (const box of Array.from(form.querySelectorAll<HTMLInputElement>('input[name="languages"]'))) {
    box.checked = (s.languages ?? []).includes(box.value as Lang);
  }
}
