import type { CompactUser, DashboardData, SegmentCategoryRate, SegmentOffer, SegmentSummary } from '../types/dashboard';

export type Selection = number[] | null;
const includes = (ids: Selection, id: number) => ids === null || ids.includes(id);
const pairKey = (row: { segment_id: number; category_id: number }) => `${row.segment_id}:${row.category_id}`;

export function filterPortfolio(data: DashboardData, segments: Selection, categories: Selection) {
  const inSelection = (row: { segment_id: number; category_id: number }) =>
    includes(segments, row.segment_id) && includes(categories, row.category_id);
  return {
    segments: data.segments.filter((row) => includes(segments, row.segment_id)),
    users: data.users_compact.filter((row) => includes(segments, row.segment_id)),
    offers: data.offers.filter(inSelection),
    rates: data.rates.filter(inSelection),
  };
}

export function summarizePortfolio(offers: SegmentOffer[], segments: SegmentSummary[]) {
  const summary = { score: 0, directPnl: 0, budget: 0, uplift: 0, cashback: 0, assignments: 0, covered: 0, population: 0 };
  const assignmentsBySegment = new Map<number, number>();
  const categories = new Map<number, { id: number; name: string; assignments: number; budget: number }>();
  for (const row of offers) {
    summary.score += row.V_mean;
    summary.directPnl += row.direct_pnl_rub;
    summary.budget += row.C_bud;
    summary.uplift += row.delta_spend;
    summary.cashback += row.expected_cb;
    summary.assignments += row.n_users;
    assignmentsBySegment.set(row.segment_id, (assignmentsBySegment.get(row.segment_id) ?? 0) + 1);
    const category = categories.get(row.category_id) ?? { id: row.category_id, name: row.name, assignments: 0, budget: 0 };
    category.assignments += row.n_users;
    category.budget += row.C_bud;
    categories.set(row.category_id, category);
  }
  const distribution = [0, 1, 2, 3].map((count) => ({ count, users: 0 }));
  for (const segment of segments) {
    const count = assignmentsBySegment.get(segment.segment_id) ?? 0;
    summary.population += segment.n_users;
    if (count > 0) summary.covered += segment.n_users;
    distribution[count].users += segment.n_users;
  }
  return { ...summary, distribution, categories: [...categories.values()] };
}

export function comparableTurnoverCurve(offers: SegmentOffer[], rates: SegmentCategoryRate[]) {
  const pairs = new Set(offers.map(pairKey));
  const scenarios = new Map<number, Map<string, number>>();
  if (!pairs.size) return [];
  for (const row of rates) {
    const key = pairKey(row);
    if (!pairs.has(key)) continue;
    const scenario = scenarios.get(row.rate_pct) ?? new Map<string, number>();
    scenario.set(key, row.total_delta_spend_rub);
    scenarios.set(row.rate_pct, scenario);
  }
  return [...scenarios.entries()]
    .filter(([, values]) => values.size === pairs.size)
    .sort(([a], [b]) => a - b)
    .map(([rate, values]) => ({ rate, uplift: [...values.values()].reduce((sum, value) => sum + value, 0) }));
}

export function createSubmission(offers: SegmentOffer[], users: CompactUser[]) {
  const bySegment = new Map<number, SegmentOffer[]>();
  for (const offer of offers) {
    const rows = bySegment.get(offer.segment_id) ?? [];
    rows.push(offer);
    bySegment.set(offer.segment_id, rows);
  }
  const lines = ['user_id;category_id;rate_pct'];
  for (const user of [...users].sort((a, b) => a.user_id - b.user_id)) {
    const rows = bySegment.get(user.segment_id);
    if (!rows) continue;
    for (const row of [...rows].sort((a, b) => a.category_id - b.category_id)) {
      lines.push(`${user.user_id};${row.category_id};${row.rate_pct}`);
    }
  }
  return { csv: `${lines.join('\n')}\n`, count: lines.length - 1 };
}
