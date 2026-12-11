import type { Role } from "./types";

const RANK: Record<Role, number> = { developer: 0, reviewer: 1, admin: 2 };

/** Mirrors the API: admin can do everything a reviewer can. */
export function hasRole(role: string | null | undefined, needed: Role): boolean {
  return role != null && role in RANK && RANK[role as Role] >= RANK[needed];
}
