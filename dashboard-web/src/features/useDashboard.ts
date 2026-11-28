import { useCallback, useEffect, useState } from 'react';
import type { DashboardData } from '../types/dashboard';

const requiredArrays = ['categories', 'segments', 'offers', 'rates', 'feature_importance', 'policy_val_comparison', 'k_sweep', 'users_compact'] as const;
type LoadState = { status: 'loading' } | { status: 'ready'; data: DashboardData } | { status: 'error' };

function isDashboardData(value: unknown): value is DashboardData {
  if (!value || typeof value !== 'object') return false;
  const input = value as Record<string, unknown>;
  return requiredArrays.every((key) => Array.isArray(input[key]))
    && typeof input.budget_limit_rub === 'number' && input.budget_limit_rub > 0
    && typeof input.n_total_users === 'number' && typeof input.lambda_client === 'number'
    && !!input.stacking_weights && typeof input.stacking_weights === 'object';
}

export function useDashboard() {
  const [state, setState] = useState<LoadState>({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch(`${import.meta.env.BASE_URL}data/dashboard_data.json`, {
          signal: controller.signal,
          cache: 'no-store',
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload: unknown = await response.json();
        if (!isDashboardData(payload)) throw new Error('Invalid dashboard data');
        if (!controller.signal.aborted) setState({ status: 'ready', data: payload });
      } catch {
        if (!controller.signal.aborted) setState({ status: 'error' });
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  const retry = useCallback(() => {
    setState({ status: 'loading' });
    setAttempt((current) => current + 1);
  }, []);

  return { state, retry };
}
