type OAuthClient = {
  auth: {
    signInWithOAuth(args: {
      provider: "google";
      options: { redirectTo: string };
    }): Promise<{ error: { message: string } | null }>;
  };
};

/** Redirects to Google; Supabase sends the user back to /keys signed in. Returns an error message or null. */
export async function signInWithGoogle(sb: OAuthClient, origin: string): Promise<string | null> {
  const { error } = await sb.auth.signInWithOAuth({
    provider: "google",
    options: { redirectTo: `${origin}/keys` },
  });
  return error ? error.message : null;
}

/** Supabase reports failed sign-ins (expired link, cancelled consent) in the redirect URL. */
export function authErrorFromUrl(href: string): string | null {
  const url = new URL(href);
  const hash = new URLSearchParams(url.hash.replace(/^#/, ""));
  return url.searchParams.get("error_description") ?? hash.get("error_description");
}

/** Email claim of a Supabase access token, for display only (the API verifies the token). */
export function emailFromToken(token: string): string | null {
  const part = token.split(".")[1];
  if (!part) return null;
  try {
    const b64 = part.replace(/-/g, "+").replace(/_/g, "/");
    const claims = JSON.parse(atob(b64.padEnd(Math.ceil(b64.length / 4) * 4, "=")));
    return typeof claims.email === "string" ? claims.email : null;
  } catch {
    return null;
  }
}
