import { expect, it } from "vitest";
import { hasRole } from "./roles";

it("ranks admin above reviewer above developer", () => {
  expect(hasRole("admin", "reviewer")).toBe(true);
  expect(hasRole("reviewer", "reviewer")).toBe(true);
  expect(hasRole("developer", "reviewer")).toBe(false);
  expect(hasRole("reviewer", "admin")).toBe(false);
  expect(hasRole(undefined, "developer")).toBe(false);
  expect(hasRole("superuser", "developer")).toBe(false);
});
