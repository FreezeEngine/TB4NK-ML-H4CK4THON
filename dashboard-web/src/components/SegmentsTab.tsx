import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { SegmentSummary } from '../types/dashboard';
import { formatRub } from '../utils/format';

interface SegmentsTabProps {
  filteredSegments: SegmentSummary[];
}

export const SegmentsTab: React.FC<SegmentsTabProps> = ({ filteredSegments }) => {
  if (filteredSegments.length === 0) {
    return (
      <div className="panel">
        <div className="empty-state">Выберите хотя бы один сегмент в фильтре слева.</div>
      </div>
    );
  }

  const profileData = filteredSegments.map((s) => ({
    shortName: `S${s.segment_id}`,
    fullName: s.segment_name,
    Путешествия: s.sh_travel_pct,
    'Кафе и рестораны': s.sh_dining_pct,
    'Авто и АЗС': s.sh_auto_pct,
    'Одежда и красота': s.sh_fashion_pct,
    'Цифра и досуг': s.sh_digital_pct,
  }));

  const scatterData = filteredSegments.map((s) => ({
    name: s.segment_name,
    elast: s.mean_elast_2pct,
    income: s.median_income_k,
    users: s.n_users,
    score: s.expected_score_rub,
    salary: s.salary_share_pct,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="panel-grid-2">
        <div className="panel">
          <h3 className="panel-title">Карта сегментов: Реакция vs Медианный доход</h3>
          <p className="panel-desc">Размер точки соответствует числу клиентов в сегменте</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 12, right: 20, bottom: 16, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis
                  type="number"
                  dataKey="elast"
                  name="Реакция при 2%"
                  unit="%"
                  fontSize={12}
                />
                <YAxis
                  type="number"
                  dataKey="income"
                  name="Мед. доход"
                  unit="k ₽"
                  fontSize={12}
                />
                <ZAxis type="number" dataKey="users" range={[80, 600]} name="Клиентов" />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ active, payload }) => {
                    if (!active || !payload || !payload.length) return null;
                    const d = payload[0].payload as (typeof scatterData)[number];
                    return (
                      <div
                        style={{
                          background: 'var(--bg-surface)',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: 'var(--radius-sm)',
                          padding: '8px 10px',
                          fontSize: '12px',
                        }}
                      >
                        <div style={{ fontWeight: 600, marginBottom: 4 }}>{d.name}</div>
                        <div>Клиентов: {d.users}</div>
                        <div>Мед. доход: {d.income}k ₽/год</div>
                        <div>Реакция при 2%: +{d.elast}%</div>
                        <div>Зарплатных: {d.salary}%</div>
                        <div>Score: {formatRub(d.score, true)}</div>
                      </div>
                    );
                  }}
                />
                <Scatter name="Сегменты" data={scatterData} fill="var(--chart-1)" fillOpacity={0.78} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">Поведенческий профиль трат по сегментам (%)</h3>
          <p className="panel-desc">Доли расходов по 5 ключевым направлениям в 2024 году</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <BarChart data={profileData} layout="vertical" margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" unit="%" fontSize={12} />
                <YAxis type="category" dataKey="shortName" width={40} fontSize={12} />
                <Tooltip
                  labelFormatter={(_label, payload) =>
                    payload && payload[0] ? (payload[0].payload as { fullName: string }).fullName : ''
                  }
                  formatter={(v: number) => `${v.toFixed(1)}%`}
                />
                <Legend />
                <Bar dataKey="Путешествия" stackId="a" fill="var(--chart-1)" />
                <Bar dataKey="Кафе и рестораны" stackId="a" fill="var(--chart-4)" />
                <Bar dataKey="Авто и АЗС" stackId="a" fill="var(--chart-5)" />
                <Bar dataKey="Одежда и красота" stackId="a" fill="var(--chart-3)" />
                <Bar dataKey="Цифра и досуг" stackId="a" fill="var(--chart-2)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel">
        <h3 className="panel-title">Сводка и интерпретация сегментов ({filteredSegments.length})</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Сегмент</th>
                <th className="num">Клиентов</th>
                <th className="num">Возраст</th>
                <th className="num">Доход (k₽)</th>
                <th className="num">Зарпл.</th>
                <th className="num">Реакция 2%</th>
                <th>Назначенные условия</th>
                <th className="num">Score (70% КБ)</th>
                <th className="num">Прямой P&amp;L</th>
                <th className="num">Бюджет</th>
              </tr>
            </thead>
            <tbody>
              {filteredSegments.map((s) => (
                <tr key={s.segment_id}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{s.segment_name}</div>
                    <div style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>{s.segment_description}</div>
                  </td>
                  <td className="num">{s.n_users}</td>
                  <td className="num">{s.mean_age.toFixed(1)}</td>
                  <td className="num">{Math.round(s.median_income_k)}</td>
                  <td className="num">{s.salary_share_pct.toFixed(0)}%</td>
                  <td className="num">+{s.mean_elast_2pct.toFixed(0)}%</td>
                  <td>{s.assigned_offers}</td>
                  <td className={`num ${s.expected_score_rub >= 0 ? 'val-pos' : 'val-neg'}`}>
                    {formatRub(s.expected_score_rub, true)}
                  </td>
                  <td className={`num ${s.direct_pnl_rub >= 0 ? 'val-pos' : 'val-neg'}`}>
                    {formatRub(s.direct_pnl_rub, true)}
                  </td>
                  <td className="num">{formatRub(s.budget_used_rub)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
