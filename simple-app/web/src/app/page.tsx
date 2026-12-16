import { Checker } from "@/components/checker";

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-xl space-y-6 px-4 py-10 sm:py-16">
      <header className="space-y-2">
        <h1 className="text-2xl font-semibold tracking-tight">Hate speech checker</h1>
        <p className="text-sm text-muted-foreground">
          Write some text or add an image, in English, Urdu or Roman Urdu.
        </p>
      </header>
      <Checker />
      <footer className="text-xs text-muted-foreground">
        Nothing you check is saved. The result comes from an AI model and can be wrong.
      </footer>
    </main>
  );
}
