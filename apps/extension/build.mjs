import { build } from "esbuild";
import { cpSync, mkdirSync, rmSync } from "node:fs";

rmSync("dist", { recursive: true, force: true });
mkdirSync("dist");
await build({
  entryPoints: { background: "src/background.ts", content: "src/content.ts", options: "src/options.ts" },
  bundle: true,
  format: "iife",
  target: "chrome120",
  outdir: "dist",
  logLevel: "info",
});
for (const [from, to] of [
  ["manifest.json", "manifest.json"],
  ["static/options.html", "options.html"],
  ["static/content.css", "content.css"],
]) {
  cpSync(from, `dist/${to}`);
}
