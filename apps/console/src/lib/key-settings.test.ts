import { describe, expect, it } from "vitest";
import { parseWords, ruleNotes, wordsToText } from "./key-settings";

describe("parseWords", () => {
  it("splits on lines and commas (Latin and Urdu) and drops blanks and repeats", () => {
    expect(parseWords("bewakoof, idiot\n\n بیوقوف، idiot \ngo to hell")).toEqual([
      "bewakoof",
      "idiot",
      "بیوقوف",
      "go to hell",
    ]);
  });
  it("round-trips", () => {
    expect(parseWords(wordsToText(["a", "b c"]))).toEqual(["a", "b c"]);
  });
});

describe("ruleNotes", () => {
  it("explains each rule in plain words", () => {
    expect(ruleNotes(["block_words"], ["bewakoof"])).toEqual([
      "Your blocked words were found: bewakoof",
    ]);
    expect(ruleNotes(["known_image"], [])[0]).toContain("already reviewed");
    expect(ruleNotes(undefined, undefined)).toEqual([]); // an older API sends neither
  });
});
