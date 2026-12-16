"use client";

import { ImagePlus, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ResultCard } from "@/components/result-card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { type CheckResult, fileProblem, IMAGE_TYPES, MAX_TEXT_CHARS, runCheck } from "@/lib/check";

export function Checker() {
  const [text, setText] = useState("");
  const [image, setImage] = useState<{ file: File; url: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<CheckResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const url = image?.url;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [image]);

  // An old answer must never stand next to something it was not given for.
  function clearAnswer() {
    setResult(null);
    setError(null);
  }

  function chooseImage(file: File | undefined) {
    if (!file) return;
    clearAnswer();
    const problem = fileProblem(file);
    if (problem) setError(problem);
    else setImage({ file, url: URL.createObjectURL(file) });
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    clearAnswer();
    setBusy(true);
    try {
      setResult(await runCheck(text, image?.file ?? null));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <form onSubmit={submit}>
        <fieldset disabled={busy} className="space-y-3">
          <Label htmlFor="text">Text</Label>
          <Textarea
            id="text"
            dir="auto"
            rows={4}
            maxLength={MAX_TEXT_CHARS}
            className="max-h-80 min-h-28"
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              clearAnswer();
            }}
          />
          {image && (
            <div className="relative w-fit">
              {/* eslint-disable-next-line @next/next/no-img-element -- a local preview */}
              <img
                src={image.url}
                alt="The image to check"
                className="max-h-64 max-w-full rounded-lg border"
              />
              <Button
                type="button"
                variant="secondary"
                size="icon"
                aria-label="Remove image"
                className="absolute top-2 right-2"
                onClick={() => {
                  setImage(null);
                  clearAnswer();
                }}
              >
                <X />
              </Button>
            </div>
          )}
          <input
            ref={fileInput}
            type="file"
            accept={IMAGE_TYPES.join(",")}
            aria-label="Image"
            className="sr-only"
            tabIndex={-1}
            onChange={(e) => {
              chooseImage(e.target.files?.[0]);
              e.target.value = ""; // so the same file can be chosen again
            }}
          />
          <div className="flex items-center justify-between gap-3">
            <Button
              type="button"
              variant="outline"
              size="lg"
              onClick={() => fileInput.current?.click()}
            >
              <ImagePlus /> {image ? "Change image" : "Add image"}
            </Button>
            <Button type="submit" size="lg" className="px-6" disabled={!text.trim() && !image}>
              {busy ? "Checking…" : "Check"}
            </Button>
          </div>
        </fieldset>
      </form>

      <div aria-live="polite">
        {busy && image && (
          <p className="text-sm text-muted-foreground">
            Reading the image. This can take a few seconds, or longer on a busy computer.
          </p>
        )}
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        {result && <ResultCard result={result} />}
      </div>
    </div>
  );
}
