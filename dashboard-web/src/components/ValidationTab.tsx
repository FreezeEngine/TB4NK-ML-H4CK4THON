import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FeatureImportanceRow, KSweepRow, PolicyComparisonRow } from '../types/dashboard';
import { formatRub } from '../utils/format';

interface ValidationTabProps {
  policyComparison: PolicyComparisonRow[];
  kSweep: KSweepRow[];
  stackingWeights: Record<string, number>;
  featureImportance: FeatureImportanceRow[];
}

const STRATEGY_LABELS: Record<string, string> = {
  '1_naive_top_spend_1pct': 'Наивный топ (1%)',
  '2_demo_kmeans_K8': 'Демо K-Means (8)',
  '3_glm_bagged_K8': 'GLM (bagged)',
  '3_lgbm_bagged_K8': 'LightGBM (bagged)',
  '3_xgb_bagged_K8': 'XGBoost (bagged)',
  '3_catboost_bagged_K8': 'CatBoost (bagged)',
  '4_stacked_behavioral_K8': 'Стекинг + Макро (8)',
  '5_stacked_hybrid_2level': 'Стекинг + Гибрид (11)',
  '6_policy_tree_scalable': 'Дерево правил O(N)',
  '7_individual_upper_bound': 'Индивид. потолок',
};

export const ValidationTab: React.FC<ValidationTabProps> = ({
  policyComparison,
  kSweep,
  stackingWeights,
  featureImportance,
}) => {
  const compData = policyComparison.map((row) => ({
    ...row,
    label: STRATEGY_LABELS[row.strategy] ?? row.strategy,
  }));

  const weightData = Object.entries(stackingWeights).map(([k, v]) => ({
    model: k.toUpperCase(),
    weightPct: Number((v * 100).toFixed(1)),
  }));

  const impData = [...featureImportance]
    .slice(0, 12)
    .reverse()
    .map((f) => ({
      feature: f.feature,
      gainM: Number((f.importance_gain / 1e6).toFixed(1)),
    }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="panel-grid-2">
        <div className="panel">
          <h3 className="panel-title">Сравнение подходов на валидации (июль–сентябрь 2025)</h3>
          <p className="panel-desc">Прямой прогноз модели (DM) и оценка на реальных акциях (DR-OPE, ₽)</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <BarChart data={compData} layout="vertical" margin={{ top: 8, right: 18, left: 20, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" tickFormatter={(v: number) => `${Math.round(v / 1000)}k`} fontSize={12} />
                <YAxis type="category" dataKey="label" width={145} fontSize={11.5} />
                <ReferenceLine x={0} stroke="var(--border-strong)" />
                <Tooltip formatter={(v: number) => formatRub(v, true)} />
                <Legend />
                <Bar dataKey="dm_score_rub" name="Direct Method (₽)" fill="var(--chart-1)" radius={[0, 4, 4, 0]} />
                <Bar dataKey="dr_score_rub" name="DR-OPE (₽)" fill="var(--chart-2)" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">Обоснование числа макро-сегментов K</h3>
          <p className="panel-desc">Зависимость прогнозного Score (₽) и воспроизводимости деревом правил (%)</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <LineChart
                data={kSweep.map((r) => ({ ...r, fidelityPct: Number((r.tree_fidelity * 100).toFixed(1)) }))}
                margin={{ top: 12, right: 20, left: 10, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="K_total" fontSize={12} />
                <YAxis yAxisId="left" tickFormatter={(v: number) => `${Math.round(v / 1000)}k`} fontSize={12} />
                <YAxis yAxisId="right" orientation="right" unit="%" domain={[60, 95]} fontSize={12} />
                <Tooltip />
                <Legend />
                <Line yAxisId="left" type="monotone" dataKey="expected_score_rub" name="Score (₽)" stroke="var(--chart-1)" strokeWidth={2.5} dot={{ r: 4 }} />
                <Line yAxisId="right" type="monotone" dataKey="fidelityPct" name="Точность дерева (%)" stroke="var(--chart-4)" strokeWidth={2.5} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel-grid-asymmetric">
        <div className="panel">
          <h3 className="panel-title">Топ-12 признаков модели реакции (LightGBM Gain, млн)</h3>
          <p className="panel-desc">Ставка кэшбэка, категория, базовый уровень трат, стаж и зарплатность</p>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer>
              <BarChart data={impData} layout="vertical" margin={{ top: 6, right: 20, left: 20, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" fontSize={12} />
                <YAxis type="category" dataKey="feature" width={160} fontSize={11.5} />
                <Tooltip formatter={(v: number) => `${v}M`} />
                <Bar dataKey="gainM" name="Gain (млн)" fill="var(--chart-1)" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">Веса мета-модели стекинга (полный 2025)</h3>
          <p className="panel-desc">Автоматический отбор весов по Out-of-Fold Poisson Deviance</p>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer>
              <BarChart data={weightData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="model" fontSize={12} />
                <YAxis unit="%" domain={[0, 80]} fontSize={12} />
                <Tooltip formatter={(v: number) => `${v}%`} />
                <Bar dataKey="weightPct" name="Вес в стекинге (%)" fill="var(--chart-2)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
