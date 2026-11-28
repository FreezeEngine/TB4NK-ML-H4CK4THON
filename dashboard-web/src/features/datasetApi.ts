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

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, '') ?? '';

async function safeFetch(input: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch {
    throw new Error('Бэкенд недоступен. Проверьте, что запущен контейнер backend-api (порт 8000).');
  }
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data?.detail) return data.detail;
  } catch {
    // ignore non-json error body
  }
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
}): Promise<{ status: string; version: DatasetVersion; fast_reopt_only: boolean }> {
  const form = new FormData();
  form.append('file', params.file);
  form.append('file_type', params.fileType);
  form.append('mode', params.mode);
  if (params.baseVersionId) form.append('base_version_id', params.baseVersionId);
  if (params.comment) form.append('comment', params.comment);

  const res = await safeFetch(`${API_BASE}/api/datasets/upload`, { method: 'POST', body: form });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as { status: string; version: DatasetVersion; fast_reopt_only: boolean };
}

export async function enqueueRetrain(versionId: string, trainMode: TrainMode): Promise<RetrainJob> {
  const res = await safeFetch(`${API_BASE}/api/retrain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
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

export async function activateVersion(versionId: string): Promise<void> {
  const res = await safeFetch(`${API_BASE}/api/versions/${encodeURIComponent(versionId)}/activate`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export function getSubmissionDownloadUrl(versionId: string): string {
  return `${API_BASE}/api/versions/${encodeURIComponent(versionId)}/submission`;
}
