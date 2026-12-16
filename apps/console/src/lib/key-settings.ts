import type { Strictness } from "./types";

export const STRICTNESS: { value: Strictness; label: string; hint: string }[] = [
  { value: "low", label: "Low", hint: "Acts only when the model is quite sure. Misses more." },
  { value: "medium", label: "Medium", hint: "The normal balance." },
  { value: "high", label: "High", hint: "Also flags borderline content. More false alarms." },
];

/** One word or phrase per line; commas (Latin or Urdu) also separate. */
export function parseWords(text: string): string[] {
  const words = text.split(/[\n,،]/).map((w) => w.trim());
  return [...new Set(words.filter(Boolean))];
}

export function wordsToText(words: string[]): string {
  return words.join("\n");
}

/** Plain sentences for the rules that changed a decision. */
export function ruleNotes(rules: string[] = [], words: string[] = []): string[] {
  const list = words.join(", ");
  const notes: Record<string, string> = {
    strictness: "Your strictness setting changed the action.",
    allow_words: `Allowed by your word list: ${list}`,
    block_words: `Your blocked words were found: ${list}`,
    known_image: "A person already reviewed this exact image, so the model was not run.",
    similar_image: "This looks like an image reviewed as harmful, so a person should check it.",
  };
  return rules.map((r) => notes[r] ?? r);
}
