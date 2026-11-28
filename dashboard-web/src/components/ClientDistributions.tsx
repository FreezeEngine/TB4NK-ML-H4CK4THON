import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import type { CompactUser } from '../types/dashboard';
import { formatPct } from '../utils/format';

const PIE_COLORS = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)', 'var(--chart-5)'];

function histogram(users: CompactUser[], key: 'age_at_window_end' | 'income_k', thresholds: number[]) {
  return [...thresholds, Infinity].map((upper, index) => {
    const lower = thresholds[index - 1];
    const label =
      lower === undefined ? `до ${upper}` : Number.isFinite(upper) ? `${lower}–${upper - 1}` : `от ${lower}`;
    return {
      label,
      count: users.filter(
        (user) => Number.isFinite(user[key]) && user[key] < upper && (lower === undefined || user[key] >= lower),
      ).length,
    };
  });
}

export function ClientDistributions({ users }: { users: CompactUser[] }) {
  const total = Math.max(1, users.length);
  const items = [
    { title: 'Возраст клиентов', description: 'Возраст на дату среза, лет', bins: histogram(users, 'age_at_window_end', [30, 45, 60, 70]) },
    { title: 'Доход клиентов', description: 'Годовой доход, тыс. ₽', bins: histogram(users, 'income_k', [300, 500, 750, 1000]) },
  ];

  return (
    <div className="panel-grid-2">
      {items.map((item) => (
        <article key={item.title} className="panel">
          <h3 className="panel-title">{item.title}</h3>
          <p className="panel-desc">{item.description}</p>
          <div className="pie-dist-layout">
            <div className="pie-dist-chart">
              <ResponsiveContainer width="100%" height={210}>
                <PieChart>
                  <Pie
                    data={item.bins}
                    dataKey="count"
                    nameKey="label"
                    cx="50%"
                    cy="50%"
                    innerRadius={48}
                    outerRadius={84}
                    paddingAngle={2}
                    stroke="var(--bg-surface)"
                    strokeWidth={2}
                    isAnimationActive={false}
                  >
                    {item.bins.map((bin, idx) => (
                      <Cell key={bin.label} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(value: number) => [
                      `${value.toLocaleString('ru-RU')} (${formatPct((value * 100) / total, 1)})`,
                      'Клиентов',
                    ]}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <ul className="pie-dist-legend">
              {item.bins.map((bin, idx) => (
                <li key={bin.label}>
                  <span className="pie-dot" style={{ background: PIE_COLORS[idx % PIE_COLORS.length] }} aria-hidden="true" />
                  <span className="pie-label">{bin.label}</span>
                  <span className="pie-val">
                    {bin.count.toLocaleString('ru-RU')} ({formatPct((bin.count * 100) / total, 0)})
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </article>
      ))}
    </div>
  );
}
