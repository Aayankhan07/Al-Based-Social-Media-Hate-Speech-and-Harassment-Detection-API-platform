import Link from "next/link";
import { Quickstart } from "@/components/quickstart";
import { API_BASE } from "@/lib/api";

export default function DocsPage() {
  return (
    <div className="space-y-8">
      <section className="space-y-3">
        <h1 className="text-xl font-semibold">Quickstart</h1>
        <ol className="list-decimal space-y-1 pl-5 text-sm">
          <li>
            <Link href="/login" className="underline">
              Sign in
            </Link>{" "}
            and create a key on the{" "}
            <Link href="/keys" className="underline">
              Keys
            </Link>{" "}
            page. Export it as <code>MODERATION_API_KEY</code>.
          </li>
          <li>Send text to <code>POST /v1/moderate/text</code>.</li>
          <li>
            Act on <code>decision.recommended_action</code> (<code>allow</code>, <code>flag</code>,{" "}
            <code>limit</code>, <code>remove</code>, <code>escalate</code>). Report wrong labels to{" "}
            <code>POST /v1/feedback</code>.
          </li>
        </ol>
        <Quickstart />
      </section>
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">API reference</h2>
        <p className="text-sm text-muted-foreground">
          Generated from the running API. Open it on its own at{" "}
          <a href={`${API_BASE}/docs`} className="underline">
            {API_BASE}/docs
          </a>
          .
        </p>
        <iframe title="API reference" src={`${API_BASE}/docs`} className="h-[800px] w-full rounded-md border" />
      </section>
    </div>
  );
}
