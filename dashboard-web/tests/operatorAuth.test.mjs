import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  OPERATOR_TOKEN_HEADER,
  buildOperatorAuthHeaders,
  canDeliverOperatorToken,
  isSameOriginUrl,
} from '../src/features/datasetApi.ts';

const ORIGIN = 'https://cashback.example.com';
const RETRAIN_URL = `${ORIGIN}/api/retrain`;

test('operator token is attached to same-origin mutating requests', () => {
  assert.deepEqual(
    buildOperatorAuthHeaders({ url: RETRAIN_URL, method: 'POST', token: '  tok  ', origin: ORIGIN }),
    { [OPERATOR_TOKEN_HEADER]: 'tok' }
  );
  assert.deepEqual(
    buildOperatorAuthHeaders({ url: '/api/datasets/upload', method: 'POST', token: 'tok', origin: ORIGIN }),
    { [OPERATOR_TOKEN_HEADER]: 'tok' }
  );
  for (const method of ['post', 'PUT', 'patch', 'DELETE']) {
    assert.deepEqual(
      buildOperatorAuthHeaders({ url: RETRAIN_URL, method, token: 'tok', origin: ORIGIN }),
      { [OPERATOR_TOKEN_HEADER]: 'tok' },
      method
    );
  }
});

test('operator token never leaks into reads, cross-origin or blank requests', () => {
  const headers = (overrides) =>
    buildOperatorAuthHeaders({ url: RETRAIN_URL, method: 'POST', token: 'tok', origin: ORIGIN, ...overrides });

  for (const method of ['GET', 'HEAD', 'OPTIONS']) {
    assert.deepEqual(headers({ method }), {}, method);
  }
  assert.deepEqual(headers({ url: 'https://api.other.example/api/retrain' }), {});
  assert.deepEqual(headers({ url: 'http://cashback.example.com/api/retrain' }), {});
  assert.deepEqual(headers({ url: 'https://cashback.example.com:8443/api/retrain' }), {});
  assert.deepEqual(headers({ origin: null }), {});
  assert.deepEqual(headers({ token: '' }), {});
  assert.deepEqual(headers({ token: '   \n' }), {});
  assert.deepEqual(headers({ token: null }), {});
  assert.deepEqual(headers({ token: undefined }), {});
});

test('same-origin check resolves relative paths against the page origin', () => {
  assert.equal(isSameOriginUrl('/api/versions', ORIGIN), true);
  assert.equal(isSameOriginUrl(`${ORIGIN}/api/versions`, ORIGIN), true);
  assert.equal(isSameOriginUrl('https://cashback.example.com:8443/api/versions', ORIGIN), false);
  assert.equal(isSameOriginUrl('//evil.example.com/api/versions', ORIGIN), false);
  assert.equal(isSameOriginUrl('/api/versions', null), false);
});

test('token delivery is decided by the real page origin, and fails closed without one', () => {
  // No window in a Node run -> nothing may be sent.
  assert.equal(canDeliverOperatorToken(), false);
  // Default Compose build keeps VITE_API_URL unset -> relative /api calls on the page origin.
  globalThis.window = { location: { origin: ORIGIN } };
  try {
    assert.equal(canDeliverOperatorToken(), true);
  } finally {
    delete globalThis.window;
  }
});

test('operator token is never written to persistent browser storage', () => {
  const sources = [
    '../src/features/datasetApi.ts',
    '../src/components/DatasetManagerModal.tsx',
  ].map((file) => readFileSync(new URL(file, import.meta.url), 'utf8'));

  for (const [index, source] of sources.entries()) {
    for (const banned of ['localStorage', 'sessionStorage', 'indexedDB', 'document.cookie']) {
      assert.equal(source.includes(banned), false, `source #${index} must not use ${banned}`);
    }
  }
});

test('password field exists and mutating API calls receive the token', () => {
  const modal = readFileSync(new URL('../src/components/DatasetManagerModal.tsx', import.meta.url), 'utf8');
  const api = readFileSync(new URL('../src/features/datasetApi.ts', import.meta.url), 'utf8');

  assert.match(modal, /type="password"/);
  assert.match(modal, /setOperatorToken/);
  assert.match(modal, /operatorToken,/);
  assert.match(api, /buildOperatorAuthHeaders/);
  for (const call of ['uploadDatasetFile', 'enqueueRetrain', 'activateVersion']) {
    assert.match(api, new RegExp(`export async function ${call}`), call);
  }
});
