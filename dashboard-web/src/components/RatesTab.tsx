import React, { useMemo } from 'react';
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
import { SegmentCategoryRate } from '../types/dashboard';
import { formatRub } from '../utils/format';

interface RatesTabProps {
  filteredRates: SegmentCategoryRate[];
}

export const RatesTab: React.FC<RatesTabProps> = ({ filteredRates }) => {
  const byRate = useMemo(() => {
    const map = new Map<
      number,
      { rate: number; rateLabel: string; upliftSum: number; count: number; score: number; directPnl: number; cb: number }
    >();
    filteredRates.forEach((r) => {
      const cur = map.get(r.rate_pct) ?? {
        rate: r.rate_pct,
        rateLabel: `${r.rate_pct}%`,
        upliftSum: 0,
        count: 0,
        score: 0,
        directPnl: 0,
        cb: 0,
      };
      cur.upliftSum += r.mean_uplift_pct;
      cur.count += 1;
      cur.score += r.total_expected_score_rub;
      cur.directPnl += r.total_direct_pnl_rub;
      cur.cb += r.total_expected_cb_rub;
      map.set(r.rate_pct, cur);
    });
    return Array.from(map.values())
      .sort((a, b) => a.rate - b.rate)
      .map((item) => ({
        ...item,
        meanUplift: item.count > 0 ? Number((item.upliftSum / item.count).toFixed(1)) : 0,
      }));
  }, [filteredRates]);

  if (byRate.length === 0) {
    return (
      <div className="panel">
        <div className="empty-state">Выберите хотя бы один сегмент и одну категорию.</div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="panel-grid-2">
        <div className="panel">
          <h3 className="panel-title">Кривая реакции на ставку (Dose-Response)</h3>
          <p className="panel-desc">Средний прогнозный прирост трат (%) по выбранным сегментам и категориям — насыщение после 5%</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <LineChart data={byRate} margin={{ top: 12, right: 20, left: 10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="rateLabel" fontSize={12} />
                <YAxis unit="%" fontSize={12} />
                <Tooltip formatter={(v: number) => `+${v.toFixed(1)}%`} />
                <Line
                  type="monotone"
                  dataKey="meanUplift"
                  name="Прирост оборота (%)"
                  stroke="var(--chart-1)"
                  strokeWidth={2.5}
                  dot={{ r: 5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">Score vs Прямой P&amp;L по ставкам (1% – 10%)</h3>
          <p className="panel-desc">Ставки 5%, 7% и 10% уводят банк в глубокий минус из-за стоимости кэшбэка</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <BarChart data={byRate} margin={{ top: 12, right: 20, left: 10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="rateLabel" fontSize={12} />
                <YAxis tickFormatter={(v: number) => `${Math.round(v / 1000)}k`} fontSize={12} />
                <ReferenceLine y={0} stroke="var(--border-strong)" />
                <Tooltip formatter={(v: number) => formatRub(v, true)} />
                <Legend />
                <Bar dataKey="score" name="Прогнозный Score (70% КБ)" fill="var(--chart-2)" radius={[4, 4, 0, 0]} />
                <Bar dataKey="directPnl" name="Прямой P&L (100% КБ)" fill="var(--chart-3)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel">
        <h3 className="panel-title">Сводка экономики по ставкам для текущего фильтра</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Ставка</th>
                <th className="num">Ср. прирост оборота</th>
                <th className="num">Прогноз выплат КБ</th>
                <th className="num">Прогнозный Score (70% КБ)</th>
                <th className="num">Прямой P&amp;L (100% КБ)</th>
              </tr>
            </thead>
            <tbody>
              {byRate.map((r) => (
                <tr key={r.rate}>
                  <td><span className="badge-rate">{r.rateLabel}</span></td>
                  <td className="num">+{r.meanUplift.toFixed(1)}%</td>
                  <td className="num">{formatRub(r.cb)}</td>
                  <td className={`num ${r.score >= 0 ? 'val-pos' : 'val-neg'}`}>{formatRub(r.score, true)}</td>
                  <td className={`num ${r.directPnl >= 0 ? 'val-pos' : 'val-neg'}`}>{formatRub(r.directPnl, true)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
