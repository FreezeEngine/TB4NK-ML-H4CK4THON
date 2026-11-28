import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { comparableTurnoverCurve, createSubmission, filterPortfolio, summarizePortfolio } from '../src/features/portfolio.ts';

const data = JSON.parse(readFileSync(new URL('../public/data/dashboard_data.json', import.meta.url), 'utf8'));

function slice(segments = null, categories = null) {
  const result = filterPortfolio(data, segments, categories);
  return { ...result, summary: summarizePortfolio(result.offers, result.segments) };
}

test('unfiltered KPIs distinguish nominal cost, Score and direct bank P&L', () => {
  const { summary } = slice();
  assert.equal(summary.covered, 1352);
  assert.equal(summary.population, 1535);
  assert.equal(summary.assignments, 4056);
  assert.equal(Math.round(summary.budget), 228052);
  assert.equal(Math.round(summary.score), 91404);
  assert.equal(Math.round(summary.directPnl), -39577);
  assert.equal(Math.round(summary.cashback), 436606);
  assert.equal(Math.round(summary.uplift), 9456357);
  assert.deepEqual(summary.distribution.map((bin) => bin.users), [183, 0, 0, 1352]);
});

test('filter intersects segment and category and does not double-count clients', () => {
  const { summary } = slice([5], [22]);
  assert.equal(summary.covered, 344);
  assert.equal(summary.population, 344);
  assert.equal(summary.assignments, 344);
  assert.deepEqual(summary.distribution.map((bin) => bin.users), [0, 344, 0, 0]);
  assert.equal(slice([5], []).summary.covered, 0);
  assert.equal(slice([], null).summary.population, 0);
});

test('curve compares only rates available for every selected offer pair', () => {
  const { offers, rates } = slice();
  const curve = comparableTurnoverCurve(offers, rates);
  assert.deepEqual(curve.map(({ rate }) => rate), [1, 2, 3, 5, 7, 10]);
  const missing = rates.filter((row) => !(row.rate_pct === 10 && row.segment_id === offers[0].segment_id && row.category_id === offers[0].category_id));
  assert.deepEqual(comparableTurnoverCurve(offers, missing).map(({ rate }) => rate), [1, 2, 3, 5, 7]);
  assert.deepEqual(comparableTurnoverCurve([], rates), []);
});

test('complete CSV exactly matches the checked-in organizer submission', () => {
  const { csv, count } = createSubmission(data.offers, data.users_compact);
  assert.equal(count, 4056);
  assert.equal(csv, readFileSync(new URL('../../submission.csv', import.meta.url), 'utf8'));
});
