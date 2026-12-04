import { expect, it } from "vitest";
import type { Usage } from "./types";
import { toChartRows } from "./usage";

const usage: Usage = {
  key_prefix: "mk_test_abc",
  from: "2026-12-01",
  to: "2026-12-03",
  total: 5,
  days: [
    { date: "2026-12-01", requests: 3, by_endpoint: { text: 3 }, by_label: { hate: 1, neutral: 2 } },
    { date: "2026-12-03", requests: 2, by_endpoint: { text: 2 }, by_label: { offensive: 2 } },
  ],
};

it("maps usage days to chart rows with every label present", () => {
  expect(toChartRows(usage)).toEqual([
    { date: "2026-12-01", hate: 1, offensive: 0, harassment: 0, neutral: 2 },
    { date: "2026-12-02", hate: 0, offensive: 0, harassment: 0, neutral: 0 },
    { date: "2026-12-03", hate: 0, offensive: 2, harassment: 0, neutral: 0 },
  ]);
});

it("returns no rows for an empty range", () => {
  expect(toChartRows({ ...usage, from: "2026-12-02", to: "2026-12-01", days: [] })).toEqual([]);
});
