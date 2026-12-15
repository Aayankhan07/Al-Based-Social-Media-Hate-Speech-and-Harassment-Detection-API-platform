import Link from "next/link";
import { Quickstart } from "@/components/quickstart";
import { Button } from "@/components/ui/button";

export default function Home() {
  return (
    <div className="space-y-10">
      <section className="space-y-4">
        <h1 className="text-3xl font-semibold tracking-tight">
          Hate speech and harassment detection for English, Urdu and Roman Urdu
        </h1>
        <p className="max-w-2xl text-muted-foreground">
          One API call returns a label (hate, offensive, harassment or neutral), a confidence score,
          the targeted group, a severity, a recommended action, and the words that drove the
          decision.
        </p>
        <div className="flex gap-3">
          <Button render={<Link href="/login" />}>Get an API key</Button>
          <Button variant="outline" render={<Link href="/playground" />}>
            Try the playground
          </Button>
        </div>
      </section>
      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Call it from your code</h2>
        <Quickstart />
      </section>
      <section className="space-y-2 text-sm">
        <h2 className="text-lg font-semibold">Limitations</h2>
        <ul className="list-disc space-y-1 pl-5 text-muted-foreground">
          <li>
            The API moderates text, images and conversation threads. Image and thread detection are
            optional per deployment: an endpoint answers 503 when its detector is not enabled.
          </li>
          <li>
            The model makes mistakes, especially on sarcasm, reclaimed slurs and code-switched text.
            Use it to prioritise human review, not to replace it.
          </li>
          <li>
            Per-language accuracy, robustness, bias and a benchmark against other moderators are
            published on the{" "}
            <Link href="/evaluation" className="underline">
              Evaluation
            </Link>{" "}
            page.
          </li>
        </ul>
      </section>
    </div>
  );
}
