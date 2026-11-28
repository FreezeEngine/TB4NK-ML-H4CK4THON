import React from 'react';
import { SegmentOffer, SegmentSummary } from '../types/dashboard';
import { formatPct, formatRub, formatShortRub } from '../utils/format';

interface KpiGridProps {
  filteredOffers: SegmentOffer[];
  filteredSegments: SegmentSummary[];
  budgetLimitRub: number;
}

export const KpiGrid: React.FC<KpiGridProps> = ({
  filteredOffers,
  filteredSegments,
  budgetLimitRub,
}) => {
  const totalScore = filteredOffers.reduce((acc, o) => acc + o.V_mean, 0);
  const totalDirectPnl = filteredOffers.reduce((acc, o) => acc + o.direct_pnl_rub, 0);
  const totalBudget = filteredOffers.reduce((acc, o) => acc + o.C_bud, 0);
  const totalDeltaSpend = filteredOffers.reduce((acc, o) => acc + o.delta_spend, 0);
  const totalCashback = filteredOffers.reduce((acc, o) => acc + o.expected_cb, 0);

  const activeSegIds = new Set(filteredOffers.map((o) => o.segment_id));
  const coveredUsers = filteredSegments
    .filter((s) => activeSegIds.has(s.segment_id))
    .reduce((acc, s) => acc + s.n_users, 0);
  const selectedUsers = filteredSegments.reduce((acc, s) => acc + s.n_users, 0);
  const budgetPct = budgetLimitRub > 0 ? (100 * totalBudget) / budgetLimitRub : 0;

  return (
    <section className="kpi-grid" aria-label="Ключевые показатели">
      <div className="kpi-card">
        <span className="kpi-label">Прогнозный Score (70% КБ)</span>
        <span className={`kpi-value ${totalScore >= 0 ? 'positive' : 'negative'}`}>
          {formatRub(totalScore, true)}
        </span>
        <span className="kpi-hint">Целевая метрика (λ = 0.3)</span>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Прямой P&amp;L банка (100% КБ)</span>
        <span className={`kpi-value ${totalDirectPnl >= 0 ? 'positive' : 'negative'}`}>
          {formatRub(totalDirectPnl, true)}
        </span>
        <span className="kpi-hint">Денежный поток без λ</span>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Расчётный бюджет (2024)</span>
        <span className="kpi-value">{formatRub(totalBudget)}</span>
        <span className="kpi-hint">{formatPct(budgetPct)} от лимита 0.25%</span>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Прирост оборота ΔS</span>
        <span className="kpi-value positive">{formatShortRub(totalDeltaSpend)}</span>
        <span className="kpi-hint">Доп. оборот за 3 мес.</span>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Прогноз выплат кэшбэка</span>
        <span className="kpi-value">{formatRub(totalCashback)}</span>
        <span className="kpi-hint">Факт. выплаты с учётом роста</span>
      </div>

      <div className="kpi-card">
        <span className="kpi-label">Клиентов с кэшбэком</span>
        <span className="kpi-value">
          {coveredUsers.toLocaleString('ru-RU')} / {selectedUsers.toLocaleString('ru-RU')}
        </span>
        <span className="kpi-hint">
          {selectedUsers > 0 ? formatPct((100 * coveredUsers) / selectedUsers) : '0.0%'} охват среза
        </span>
      </div>
    </section>
  );
};
