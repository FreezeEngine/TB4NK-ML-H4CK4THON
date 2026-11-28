import React, { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { SegmentOffer, SegmentSummary } from '../types/dashboard';
import { AnalyticTable } from './AnalyticTable';
import { formatPct, formatRub, formatShortRub } from '../utils/format';

interface OffersTabProps {
  filteredOffers: SegmentOffer[];
  filteredSegments: SegmentSummary[];
}

export const OffersTab: React.FC<OffersTabProps> = ({ filteredOffers, filteredSegments }) => {
  const uniqueCategories = useMemo(() => {
    const map = new Map<number, string>();
    filteredOffers.forEach((o) => map.set(o.category_id, o.name));
    return Array.from(map.entries()).map(([id, name]) => ({ id, name }));
  }, [filteredOffers]);

  const offerLookup = useMemo(() => {
    const map = new Map<string, SegmentOffer>();
    filteredOffers.forEach((o) => map.set(`${o.segment_id}:${o.category_id}`, o));
    return map;
  }, [filteredOffers]);

  const byCategory = useMemo(() => {
    const map = new Map<
      string,
      { name: string; budget: number; score: number; directPnl: number }
    >();
    filteredOffers.forEach((o) => {
      const cur = map.get(o.name) ?? { name: o.name, budget: 0, score: 0, directPnl: 0 };
      cur.budget += o.C_bud;
      cur.score += o.V_mean;
      cur.directPnl += o.direct_pnl_rub;
      map.set(o.name, cur);
    });
    return Array.from(map.values()).sort((a, b) => b.score - a.score);
  }, [filteredOffers]);

  if (filteredOffers.length === 0) {
    return (
      <div className="panel">
        <div className="empty-state">
          Нет назначенных предложений для выбранной комбинации сегментов и категорий.
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="panel-grid-asymmetric">
        <div className="panel">
          <h3 className="panel-title">Матрица назначений: Сегмент × Категория</h3>
          <p className="panel-desc">В ячейке указана ставка кэшбэка (%) и прогнозный Score за Q4</p>
          <div className="table-wrap has-mobile-records" tabIndex={0} role="region" aria-label="Прокрутка: матрица назначений">
            <table className="heatmap-table">
              <thead>
                <tr>
                  <th className="row-head">Сегмент</th>
                  {uniqueCategories.map((c) => (
                    <th key={c.id}>{c.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filteredSegments
                  .filter((s) => s.n_offers_assigned > 0)
                  .map((seg) => (
                    <tr key={seg.segment_id}>
                      <th className="row-head">{seg.segment_name}</th>
                      {uniqueCategories.map((cat) => {
                        const off = offerLookup.get(`${seg.segment_id}:${cat.id}`);
                        const rClass = off ? `r${Math.min(off.rate_pct, 3)}` : 'r0';
                        return (
                          <td key={cat.id}>
                            <div
                              className={`heat-cell ${rClass}`}
                              title={
                                off
                                  ? `${seg.segment_name} — ${cat.name}: ${off.rate_pct}%, Score ${formatRub(off.V_mean, true)}, Прямой P&L ${formatRub(off.direct_pnl_rub, true)}`
                                  : 'Не назначено'
                              }
                            >
                              {off ? (
                                <>
                                  <span className="heat-rate">{off.rate_pct}%</span>
                                  <span className="heat-score">{formatShortRub(off.V_mean)}</span>
                                </>
                              ) : (
                                '—'
                              )}
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <ul className="mobile-records" aria-label="Матрица назначений">{filteredSegments.map((segment) => {
            const assigned = uniqueCategories.flatMap((category) => {
              const offer = offerLookup.get(`${segment.segment_id}:${category.id}`);
              return offer ? [offer] : [];
            });
            if (!assigned.length) return null;
            return <li key={segment.segment_id}><h4>{segment.segment_name}</h4><dl>{assigned.map((offer) =>
              <div key={offer.category_id}><dt>{offer.name}</dt><dd>{offer.rate_pct}% · {formatRub(offer.V_mean, true)}</dd></div>,
            )}</dl></li>;
          })}</ul>
        </div>

        <div className="panel">
          <h3 className="panel-title">Бюджет, Score и Прямой P&amp;L по категориям</h3>
          <p className="panel-desc">Сравнение расчётного бюджета (2024), конкурсного Score и прямого P&amp;L (₽)</p>
          <div style={{ width: '100%', height: 380 }}>
            <ResponsiveContainer>
              <BarChart data={byCategory} layout="vertical" margin={{ top: 8, right: 20, left: 20, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" tickFormatter={(v: number) => `${Math.round(v / 1000)}k`} fontSize={12} />
                <YAxis type="category" dataKey="name" width={135} fontSize={12} />
                <Tooltip formatter={(value: number) => formatRub(value, true)} />
                <Legend />
                <Bar dataKey="budget" name="Бюджет (2024)" fill="var(--chart-1)" radius={[0, 4, 4, 0]} />
                <Bar dataKey="score" name="Score (70% КБ)" fill="var(--chart-2)" radius={[0, 4, 4, 0]} />
                <Bar dataKey="directPnl" name="Прямой P&L (100% КБ)" fill="var(--chart-3)" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel">
        <h3 className="panel-title">Детальная таблица предложений ({filteredOffers.length})</h3>
        <AnalyticTable label="Детальные предложения" rows={filteredOffers} rowKey={(row) => `${row.segment_id}-${row.category_id}`} columns={[
          { label: 'Сегмент', render: (row) => row.segment_name },
          { label: 'Категория', render: (row) => row.name },
          { label: 'Ставка', numeric: true, render: (row) => <span className="badge-rate">{row.rate_pct}%</span> },
          { label: 'Маржа', numeric: true, render: (row) => formatPct(row.m_c * 100) },
          { label: 'Клиентов', numeric: true, render: (row) => row.n_users },
          { label: 'Δ Оборот', numeric: true, render: (row) => formatRub(row.delta_spend, true) },
          { label: 'Выплаты КБ', numeric: true, render: (row) => formatRub(row.expected_cb) },
          { label: 'Бюджет (2024)', numeric: true, render: (row) => formatRub(row.C_bud) },
          { label: 'Score (70% КБ)', numeric: true, render: (row) => <span className={row.V_mean >= 0 ? 'val-pos' : 'val-neg'}>{formatRub(row.V_mean, true)}</span> },
          { label: 'Прямой финрез', numeric: true, render: (row) => <span className={row.direct_pnl_rub >= 0 ? 'val-pos' : 'val-neg'}>{formatRub(row.direct_pnl_rub, true)}</span> },
        ]} />
      </div>
    </div>
  );
};
