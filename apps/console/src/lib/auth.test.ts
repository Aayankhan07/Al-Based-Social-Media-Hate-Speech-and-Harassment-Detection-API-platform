import { expect, it, vi } from "vitest";
import { authErrorFromUrl, emailFromToken, signInWithGoogle } from "./auth";

it("starts Google sign-in and returns to the keys page", async () => {
  const signInWithOAuth = vi.fn().mockResolvedValue({ data: {}, error: null });
  const err = await signInWithGoogle({ auth: { signInWithOAuth } }, "https://console.example");
  expect(err).toBeNull();
  expect(signInWithOAuth).toHaveBeenCalledWith({
    provider: "google",
    options: { redirectTo: "https://console.example/keys" },
  });
});

it("returns the provider error message", async () => {
  const signInWithOAuth = vi.fn().mockResolvedValue({
    data: {},
    error: { message: "provider is not enabled" },
  });
  expect(await signInWithGoogle({ auth: { signInWithOAuth } }, "https://c")).toBe(
    "provider is not enabled",
  );
});

it("reads a sign-in error Supabase put in the redirect URL", () => {
  const url =
    "https://c/keys?error=access_denied&error_code=otp_expired&error_description=Email+link+is+invalid+or+has+expired#error=access_denied";
  expect(authErrorFromUrl(url)).toBe("Email link is invalid or has expired");
  expect(authErrorFromUrl("https://c/keys#error_description=Bad+thing")).toBe("Bad thing");
  expect(authErrorFromUrl("https://c/keys?code=abc")).toBeNull();
});

const b64url = (o: object) => Buffer.from(JSON.stringify(o)).toString("base64url");

it("reads the email shown in the header from the session token", () => {
  expect(emailFromToken(`h.${b64url({ email: "a@b.co", sub: "u" })}.s`)).toBe("a@b.co");
  expect(emailFromToken(`h.${b64url({ sub: "u" })}.s`)).toBeNull();
  expect(emailFromToken("not-a-jwt")).toBeNull();
});
