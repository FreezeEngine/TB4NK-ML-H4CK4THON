import LinearProgress from '@mui/material/LinearProgress';
import type { CompactUser } from '../types/dashboard';

function histogram(users: CompactUser[], key: 'age_at_window_end' | 'income_k', thresholds: number[]) {
  return [...thresholds, Infinity].map((upper, index) => {
    const lower = thresholds[index - 1];
    const label = lower === undefined ? `меньше ${upper}` : Number.isFinite(upper) ? `от ${lower} до <${upper}` : `от ${lower}`;
    return { label, count: users.filter((user) => Number.isFinite(user[key]) && user[key] < upper && (lower === undefined || user[key] >= lower)).length };
  });
}

export function ClientDistributions({ users }: { users: CompactUser[] }) {
  const items = [
    { title: 'Возраст клиентов', description: 'Возраст на дату среза, лет', bins: histogram(users, 'age_at_window_end', [30, 45, 60, 70]) },
    { title: 'Доход клиентов', description: 'Годовой доход, тыс. ₽', bins: histogram(users, 'income_k', [300, 500, 750, 1000]) },
  ];
  return <div className="panel-grid-2">{items.map((item) => {
    const total = item.bins.reduce((n, bin) => n + bin.count, 0);
    const share = (count: number) => total ? count / total * 100 : 0;
    return <article key={item.title} className="panel"><h3 className="panel-title">{item.title}</h3><p className="panel-desc">{item.description}. Доли среди клиентов с известным значением ({total.toLocaleString('ru-RU')}).</p>
      <ul className="distribution-list">{item.bins.map(({ label, count }) => <li key={label}><span>{label}</span><LinearProgress value={share(count)} variant="determinate" aria-hidden="true" /><span>{share(count).toLocaleString('ru-RU', {maximumFractionDigits: 1})}% ({count.toLocaleString('ru-RU')})</span></li>)}</ul>
    </article>;
  })}</div>;
}
