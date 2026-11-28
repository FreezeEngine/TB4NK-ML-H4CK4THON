export type DatasetFileType =
  | 'categories'
  | 'offer_rules'
  | 'users'
  | 'cards'
  | 'offers_log'
  | 'transactions';

export type UploadMode = 'replace' | 'append';
export type TrainMode = 'fast' | 'full';

export interface VersionMetrics {
  expected_score_rub?: number;
  direct_pnl_rub?: number;
  expected_delta_spend_rub?: number;
  expected_cashback_rub?: number;
  budget_used_rub?: number;
  budget_util_pct?: number;
  n_client_offers?: number;
  n_clients_covered?: number;
}

export interface DatasetVersion {
  version_id: string;
  parent_version_id: string | null;
  created_at: string;
  status: 'uploaded' | 'training' | 'ready' | 'failed';
  comment: string;
  updated_files: string[];
  metrics: VersionMetrics;
}

export interface VersionsResponse {
  active_version_id: string;
  versions: DatasetVersion[];
}

export interface RetrainJob {
  job_id: string;
  version_id: string;
  train_mode: TrainMode;
  status: 'queued' | 'running' | 'done' | 'failed';
  step: string;
  progress_pct: number;
  created_at: string;
  updated_at: string;
  error: string | null;
  metrics: VersionMetrics;
}

export const OPERATOR_TOKEN_HEADER = 'X-Operator-Token';

export const OPERATOR_TOKEN_MISSING_MESSAGE =
  'Требуется токен оператора: введите его в поле «Пароль оператора» и повторите действие.';

const MUTATING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

/** Vite injects `import.meta.env`; plain Node runs (tests) do not, so guard the access. */
function readApiBase(): string {
  try {
    return (import.meta.env.VITE_API_URL as string | undefined) ?? '';
  } catch {
    return '';
  }
}

const API_BASE = readApiBase().replace(/\/+$/, '');

function pageOrigin(): string | null {
  if (typeof window === 'undefined' || !window.location) return null;
  const origin = window.location.origin;
  return origin && origin !== 'null' ? origin : null;
}

export function isSameOriginUrl(url: string, origin: string | null = pageOrigin()): boolean {
  if (!origin) return false;
  try {
    return new URL(url, `${origin}/`).origin === origin;
  } catch {
    return false;
  }
}

/**
 * Operator token is attached only to mutating requests that stay on the page's own
 * origin. The token never leaves the tab in any other request shape, and it is not
 * persisted anywhere: callers keep it in component state.
 */
export function buildOperatorAuthHeaders(params: {
  url: string;
  method: string;
  token?: string | null;
  origin?: string | null;
}): Record<string, string> {
  const trimmed = (params.token ?? '').trim();
  if (!trimmed) return {};
  if (!MUTATING_METHODS.has(params.method.toUpperCase())) return {};
  const origin = params.origin === undefined ? pageOrigin() : params.origin;
  if (!isSameOriginUrl(params.url, origin)) return {};
  return { [OPERATOR_TOKEN_HEADER]: trimmed };
}

/** False when VITE_API_URL points at another origin, where the token cannot be sent. */
export function canDeliverOperatorToken(): boolean {
  return isSameOriginUrl(`${API_BASE}/api/versions`);
}

async function safeFetch(input: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch {
    throw new Error('Бэкенд недоступен. Проверьте, что запущен контейнер backend-api (порт 8000).');
  }
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data?.detail === 'string' && data.detail) return data.detail;
  } catch {
    // ignore non-json error body
  }
  if (res.status === 401 || res.status === 403) return OPERATOR_TOKEN_MISSING_MESSAGE;
  if (res.status === 502 || res.status === 503 || res.status === 504) {
    return `Сервис переобучения временно недоступен (HTTP ${res.status}).`;
  }
  return `Ошибка сервера (HTTP ${res.status})`;
}

export async function fetchVersions(): Promise<VersionsResponse> {
  const res = await safeFetch(`${API_BASE}/api/versions`, { cache: 'no-store' });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as VersionsResponse;
}

export async function uploadDatasetFile(params: {
  file: File;
  fileType: DatasetFileType;
  mode: UploadMode;
  baseVersionId: string;
  comment: string;
  operatorToken?: string | null;
}): Promise<{ status: string; version: DatasetVersion; fast_reopt_only: boolean }> {
  const form = new FormData();
  form.append('file', params.file);
  form.append('file_type', params.fileType);
  form.append('mode', params.mode);
  if (params.baseVersionId) form.append('base_version_id', params.baseVersionId);
  if (params.comment) form.append('comment', params.comment);

  const url = `${API_BASE}/api/datasets/upload`;
  const res = await safeFetch(url, {
    method: 'POST',
    body: form,
    headers: buildOperatorAuthHeaders({ url, method: 'POST', token: params.operatorToken }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as { status: string; version: DatasetVersion; fast_reopt_only: boolean };
}

export async function enqueueRetrain(
  versionId: string,
  trainMode: TrainMode,
  operatorToken?: string | null
): Promise<RetrainJob> {
  const url = `${API_BASE}/api/retrain`;
  const res = await safeFetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...buildOperatorAuthHeaders({ url, method: 'POST', token: operatorToken }),
    },
    body: JSON.stringify({ version_id: versionId, train_mode: trainMode }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const payload = (await res.json()) as { job: RetrainJob };
  return payload.job;
}

export async function fetchJob(jobId: string): Promise<RetrainJob> {
  const res = await safeFetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`, { cache: 'no-store' });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as RetrainJob;
}

export async function activateVersion(versionId: string, operatorToken?: string | null): Promise<void> {
  const url = `${API_BASE}/api/versions/${encodeURIComponent(versionId)}/activate`;
  const res = await safeFetch(url, {
    method: 'POST',
    headers: buildOperatorAuthHeaders({ url, method: 'POST', token: operatorToken }),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export function getSubmissionDownloadUrl(versionId: string): string {
  return `${API_BASE}/api/versions/${encodeURIComponent(versionId)}/submission`;
}
