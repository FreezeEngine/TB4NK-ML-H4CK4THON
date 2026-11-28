import type { ReactNode } from 'react';
import IconButton from '@mui/material/IconButton';
import LinearProgress from '@mui/material/LinearProgress';
import Tooltip from '@mui/material/Tooltip';
import { ArrowUpRight } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from 'recharts';
import artwork from '../assets/coverage-spheres.webp';
import { pageHref, pages, type Page } from '../features/navigation';
import { comparableTurnoverCurve, summarizePortfolio } from '../features/portfolio';
import { formatPct, formatRub, formatShortRub } from '../utils/format';

type Summary = ReturnType<typeof summarizePortfolio>;
type Curve = ReturnType<typeof comparableTurnoverCurve>;
const number = (value: number) => value.toLocaleString('ru-RU');

function PortfolioCard({ title, className = '', link, children }: { title: string; className?: string; link?: Page; children: ReactNode }) {
  return (
    <article className={`portfolio-card ${className}`}>
      <div className="portfolio-card-head">
        <h2>{title}</h2>
        {link && <Tooltip title={`Открыть: ${pages[link].label}`}>
          <IconButton component="a" className="card-link" href={pageHref(link)} aria-label={`Открыть: ${pages[link].label}`}><ArrowUpRight size={19} /></IconButton>
        </Tooltip>}
      </div>
      {children}
    </article>
  );
}

function CoverageCard({ summary }: { summary: Summary }) {
  const coverage = summary.population ? formatPct(summary.covered * 100 / summary.population) : '—';
  const max = Math.max(1, ...summary.distribution.map((item) => item.users));
  return (
    <PortfolioCard title="Охват клиентов" className="coverage-card" link="segments">
      <div className="coverage-art" aria-hidden="true"><img src={artwork} alt="" width="1200" height="800" fetchPriority="high" /></div>
      <div className="coverage-details">
        <div className="coverage-total flex items-start justify-between gap-2">
          <div><p className="portfolio-value" data-testid="coverage">{coverage}</p><p className="muted">из {number(summary.population)} клиентов</p></div>
          <span className="coverage-chip">{number(summary.covered)}</span>
        </div>
        <h3>Категорий на клиента</h3>
        <ul className="coverage-bars" aria-label="Распределение клиентов по числу категорий">
          {summary.distribution.map(({ count, users }) => (
            <li key={count} aria-label={`${count} категорий: ${number(users)} клиентов`}>
              <span className="coverage-bar" data-highlight={users > 0 && users === max}
                style={{ height: `${(users / max) * 44}px` }}><span>{number(users)}</span></span>
              <span className="muted">{count}</span>
            </li>
          ))}
        </ul>
      </div>
    </PortfolioCard>
  );
}

type CategoryData = Summary['categories'];
function CategoryBars({ categories, metric }: { categories: CategoryData; metric: 'assignments' | 'budget' }) {
  const ordered = [...categories].sort((a, b) => b[metric] - a[metric]);
  const max = Math.max(1, ...ordered.map((row) => row[metric]));
  if (!ordered.length) return <p className="chart-empty muted">Нет назначений по выбранным фильтрам.</p>;
  return (
    <ul className="category-bars" aria-label={metric === 'budget' ? 'Бюджет по категориям' : 'Назначения по категориям'}>
      {ordered.map((row, index) => (
        <li key={row.id} data-highlight={index === 0}>
          <div className="category-fill-track" aria-hidden="true">
            <div className={`category-fill${metric === 'assignments' ? ' striped' : ''}`} style={{ height: `${row[metric] * 100 / max}%` }} />
          </div>
          <span className="category-amount" title={metric === 'budget' ? formatRub(row[metric]) : undefined}>
            {metric === 'budget' ? formatShortRub(row.budget, false) : number(row.assignments)}
          </span>
          <span className="category-name">{row.name}</span>
        </li>
      ))}
    </ul>
  );
}

export function BudgetCard({ amount, limit, link }: { amount: number; limit: number; link?: Page }) {
  const used = amount / limit * 100;
  return (
    <PortfolioCard title="Бюджет квартала" className="budget-card" link={link}>
      <p className="portfolio-value" data-testid="nominal-cost">{formatPct(used)}</p>
      <p className="muted">Расчётный расход по базе 2024 · IV квартал 2025</p>
      <div className="budget-progress">
        <span className="budget-percent">{formatRub(amount)}</span>
        <LinearProgress variant="determinate" value={Math.min(used, 100)} aria-label="Доля общего лимита" aria-valuetext={formatPct(used)} />
      </div>
      <dl className="budget-details">
        <div><dt>Лимит · 0,25%</dt><dd>{formatRub(limit)}</dd></div>
        <div><dt>Остаток от общего лимита</dt><dd>{formatRub(limit - amount)}</dd></div>
      </dl>
      <p className="budget-foot muted">Лимит на весь портфель; остаток рассчитан после расходов видимого среза.</p>
    </PortfolioCard>
  );
}

function TurnoverCard({ value, curve }: { value: number; curve: Curve }) {
  return (
    <PortfolioCard title="Прирост оборота" className="turnover-card" link="economics">
      <p className="portfolio-value">{formatShortRub(value)}</p>
      <p className="muted">Прогноз при выбранных ставках за квартал</p>
      <div className="curve-caption">Сценарии единой ставки для назначенных пар</div>
      {curve.length ? (
        <figure className="turnover-chart" aria-label={`Прогноз прироста: ${curve.map((point) => `${point.rate}% — ${formatRub(point.uplift)}`).join('; ')}`}>
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={curve} margin={{ top: 8, right: 14, bottom: 0, left: 0 }} accessibilityLayer>
              <defs><linearGradient id="turnover-fill" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor="var(--chart-1)" stopOpacity={0.39} />
                <stop offset="100%" stopColor="var(--chart-1)" stopOpacity={0.02} />
              </linearGradient></defs>
              <CartesianGrid vertical={false} stroke="var(--border-subtle)" />
              <XAxis dataKey="rate" type="number" ticks={curve.map((point) => point.rate)} domain={['dataMin', 'dataMax']}
                tickFormatter={(rate) => `${rate}%`} tickLine={false} axisLine={false} minTickGap={8} />
              <YAxis tickFormatter={(amount) => formatShortRub(amount, false).replace(' ₽', '')} width={57} tickLine={false} axisLine={false} tickCount={4} />
              <ChartTooltip labelFormatter={(rate) => `Ставка ${rate}%`} formatter={(amount: number) => [formatRub(amount, true), 'Прирост']} />
              <Area type="monotone" dataKey="uplift" fill="url(#turnover-fill)" stroke="var(--chart-1)" strokeWidth={2.5}
                dot={curve.length === 1} isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </figure>
      ) : <p className="chart-empty muted">Нет сопоставимых сценариев для выбранных предложений.</p>}
    </PortfolioCard>
  );
}

export function PortfolioMetrics({ summary }: { summary: Summary }) {
  return (
    <section className="portfolio-metrics" aria-label="Финансовые показатели">
      <article className="portfolio-card metric-card">
        <h2>Конкурсный Score</h2>
        <p className={`metric-value ${summary.score > 0 ? 'val-pos' : summary.score < 0 ? 'val-neg' : ''}`} data-testid="score">{formatRub(summary.score, true)}</p>
        <p className="muted metric-formula">Score = Σ (m_c · ΔS − 0.7 · КБ)</p>
      </article>
      <article className="portfolio-card metric-card"><h2>Прямой финрез банка</h2><p className={`metric-value ${summary.directPnl < 0 ? 'val-neg' : ''}`} data-testid="direct-pnl">{formatRub(summary.directPnl, true)}</p><p className="muted">Доп. маржа минус 100% выплат</p></article>
      <article className="portfolio-card metric-card"><h2>Прогноз выплат</h2><p className="metric-value">{formatRub(summary.cashback)}</p><p className="muted">С учётом прироста оборота</p></article>
    </section>
  );
}

function CategoryCostCard({ summary, link }: { summary: Summary; link?: Page }) {
  return (
    <PortfolioCard title="Стоимость предложений" className="cost-card" link={link}>
      <p className="portfolio-value">{formatRub(summary.budget)}</p>
      <p className="muted">Расчётный расход по категориям</p>
      <CategoryBars categories={summary.categories} metric="budget" />
    </PortfolioCard>
  );
}

export function BudgetView({ summary, limit }: { summary: Summary; limit: number }) {
  return <div className="view-stack">
    <PortfolioMetrics summary={summary} />
    <div className="budget-layout"><BudgetCard amount={summary.budget} limit={limit} /><CategoryCostCard summary={summary} /></div>
    <p className="muted methodology">Расчётный бюджет: ставка × три среднемесячных объёма положительных покупок 2024 года. Это не прогноз выплат и не финансовый результат банка.</p>
  </div>;
}

export function PortfolioOverview({ summary, limit, curve }: { summary: Summary; limit: number; curve: Curve }) {
  return <div className="view-stack">
    <div className="overview-grid">
      <CoverageCard summary={summary} />
      <PortfolioCard title="Категории" className="recommendations-card" link="offers">
        <p className="portfolio-value" data-testid="assignments">{number(summary.assignments)}</p>
        <p className="muted">Назначений на квартал · клиент × категория</p>
        <CategoryBars categories={summary.categories} metric="assignments" />
      </PortfolioCard>
      <BudgetCard amount={summary.budget} limit={limit} link="economics" />
      <CategoryCostCard summary={summary} link="economics" />
      <TurnoverCard value={summary.uplift} curve={curve} />
    </div>
  </div>;
}
