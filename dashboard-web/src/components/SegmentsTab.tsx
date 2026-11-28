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
import { CompactUser, SegmentSummary } from '../types/dashboard';
import { AnalyticTable } from './AnalyticTable';
import { formatPct, formatRub } from '../utils/format';
import { ClientDistributions } from './ClientDistributions';

interface SegmentsTabProps {
  filteredSegments: SegmentSummary[];
  filteredUsers: CompactUser[];
}

export const SegmentsTab: React.FC<SegmentsTabProps> = ({ filteredSegments, filteredUsers }) => {
  if (filteredSegments.length === 0) {
    return (
      <div className="panel">
        <div className="empty-state">Выберите хотя бы один сегмент в фильтре над графиками.</div>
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
          <h3 className="panel-title">Карта сегментов: Медианный доход vs Реакция</h3>
          <p className="panel-desc">Размер точки соответствует числу клиентов в сегменте</p>
          <div style={{ width: '100%', height: 340 }}>
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 12, right: 20, bottom: 16, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis
                  type="number"
                  dataKey="income"
                  name="Мед. доход"
                  unit="k ₽"
                  fontSize={12}
                />
                <YAxis
                  type="number"
                  dataKey="elast"
                  name="Реакция при 2%"
                  unit="%"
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

      <ClientDistributions users={filteredUsers} />
      <div className="panel">
        <h3 className="panel-title">Сводка и интерпретация сегментов ({filteredSegments.length})</h3>
        <AnalyticTable label="Сводка сегментов" rows={filteredSegments} rowKey={(row) => row.segment_id} columns={[
          { label: 'Сегмент', render: (row) => <><strong>{row.segment_name}</strong><p className="muted">{row.segment_description}</p></> },
          { label: 'Клиентов', numeric: true, render: (row) => row.n_users },
          { label: 'Возраст', numeric: true, render: (row) => row.mean_age.toLocaleString('ru-RU') },
          { label: 'Доход, тыс. ₽', numeric: true, render: (row) => Math.round(row.median_income_k) },
          { label: 'Зарплатных', numeric: true, render: (row) => formatPct(row.salary_share_pct, 0) },
          { label: 'Реакция при 2%', numeric: true, render: (row) => formatPct(row.mean_elast_2pct, 0) },
          { label: 'Назначенные условия', render: (row) => row.assigned_offers },
          { label: 'Score (70% КБ)', numeric: true, render: (row) => <span className={row.expected_score_rub >= 0 ? 'val-pos' : 'val-neg'}>{formatRub(row.expected_score_rub, true)}</span> },
          { label: 'Прямой финрез', numeric: true, render: (row) => <span className={row.direct_pnl_rub >= 0 ? 'val-pos' : 'val-neg'}>{formatRub(row.direct_pnl_rub, true)}</span> },
          { label: 'Бюджет', numeric: true, render: (row) => formatRub(row.budget_used_rub) },
        ]} />
      </div>
    </div>
  );
};
