// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { fillForm, readForm } from "./options-form";

describe("options form", () => {
  it("round-trips settings", () => {
    document.body.innerHTML = `<form>
      <input name="apiBase"><input name="apiKey">
      <select name="sensitivity"><option value="flag">flag</option><option value="limit">limit</option><option value="remove">remove</option></select>
      <input type="checkbox" name="languages" value="en"><input type="checkbox" name="languages" value="ur"><input type="checkbox" name="languages" value="ur-Latn">
    </form>`;
    const form = document.querySelector("form")!;
    fillForm(form, { apiBase: "https://api.example.org", apiKey: "mk_test_x", sensitivity: "limit", languages: ["en", "ur-Latn"] });
    expect(readForm(form)).toEqual({ apiBase: "https://api.example.org", apiKey: "mk_test_x", sensitivity: "limit", languages: ["en", "ur-Latn"] });
  });
});
