export type Problem = {
  type: string;
  title: string;
  status: number;
  detail: string;
  request_id?: string;
  errors?: unknown[];
  reasons?: string[];
};

export class ApiProblem extends Error {
  constructor(public problem: Problem) {
    super(problem.title);
  }
}

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export async function apiFetch<T>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  // FormData bodies get no content-type so the browser sets the multipart boundary.
  const isForm = typeof FormData !== "undefined" && init.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isForm ? {} : { "content-type": "application/json" }),
    ...(init.headers as Record<string, string>),
  };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    const body = await res
      .json()
      .catch(() => ({ type: "unknown", title: res.statusText, status: res.status, detail: "" }));
    throw new ApiProblem(body);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}
