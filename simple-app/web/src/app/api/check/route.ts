import { MAX_IMAGE_BYTES } from "@/lib/check";

// Room for the text and the form's own lines next to the largest image.
const MAX_BODY = MAX_IMAGE_BYTES + 256 * 1024;

/** Passes the form on to the Python checker, which the browser cannot reach itself. */
export async function POST(request: Request) {
  if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY) {
    return Response.json({ error: "The image is too big. The limit is 5 MB." }, { status: 413 });
  }
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json({ error: "The form could not be read." }, { status: 400 });
  }
  try {
    const res = await fetch(`${process.env.CHECKER_URL ?? "http://127.0.0.1:8200"}/check`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(280_000),
    });
    return Response.json(await res.json(), { status: res.status });
  } catch (e) {
    if (e instanceof Error && e.name === "TimeoutError") {
      return Response.json({ error: "The check took too long. Please try again." }, { status: 503 });
    }
    return Response.json(
      { error: "The checker is not ready. It needs about a minute to start; please try again." },
      { status: 503 },
    );
  }
}
