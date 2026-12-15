import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const m = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));

describe("manifest", () => {
  it("is MV3 with the least permissions", () => {
    expect(m.manifest_version).toBe(3);
    expect(m.permissions).toEqual(["storage"]);
    expect(m.host_permissions).toBeUndefined();
    expect(m.optional_host_permissions).toEqual(["https://*/*", "http://localhost/*", "http://127.0.0.1/*"]);
  });

  it("runs on YouTube and calls the API from the service worker", () => {
    expect(m.content_scripts).toEqual([
      { matches: ["https://www.youtube.com/*"], js: ["content.js"], css: ["content.css"], run_at: "document_idle" },
    ]);
    expect(m.background).toEqual({ service_worker: "background.js" });
    expect(m.options_page).toBe("options.html");
    expect(m.description).toMatch(/demo/i);
  });
});
