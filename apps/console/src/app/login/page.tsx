"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { signInWithGoogle } from "@/lib/auth";
import { getSupabase } from "@/lib/supabase";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [state, setState] = useState<"idle" | "sending" | "sent" | "error">("idle");
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setState("sending");
    const { error } = await getSupabase().auth.signInWithOtp({
      email,
      options: { emailRedirectTo: `${window.location.origin}/keys` },
    });
    if (error) {
      setError(error.message);
      setState("error");
    } else setState("sent");
  }

  async function google() {
    setState("sending");
    const message = await signInWithGoogle(getSupabase(), window.location.origin);
    if (message) {
      setError(message);
      setState("error");
    }
  }

  return (
    <Card className="mx-auto max-w-md">
      <CardHeader>
        <CardTitle>Sign in</CardTitle>
        <CardDescription>
          Continue with Google, or get a one-time sign-in link by email.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {state === "sent" ? (
          <p className="text-sm">Check your email for the sign-in link.</p>
        ) : (
          <div className="space-y-4">
            <Button
              type="button"
              variant="outline"
              className="w-full"
              onClick={google}
              disabled={state === "sending"}
            >
              Continue with Google
            </Button>
            <p className="text-center text-xs text-muted-foreground">or</p>
            <form onSubmit={submit} className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="email">Email</Label>
                <Input
                  id="email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
              {state === "error" && <p className="text-sm text-destructive">{error}</p>}
              <Button type="submit" disabled={state === "sending"}>
                {state === "sending" ? "Sending…" : "Send sign-in link"}
              </Button>
            </form>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
