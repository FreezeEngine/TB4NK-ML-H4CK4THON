import { useSyncExternalStore } from 'react';
import { ChartNoAxesCombined, FlaskConical, Gift, Grid3x3, LayoutGrid, UsersRound } from 'lucide-react';

export const pages = {
  overview: { label: 'Обзор', title: 'Персональный кешбэк', icon: LayoutGrid },
  segments: { label: 'Сегменты', title: 'Портрет сегментов', icon: UsersRound },
  offers: { label: 'Рекомендации', title: 'Рекомендации', icon: Gift },
  economics: { label: 'Экономика', title: 'Экономика', icon: ChartNoAxesCombined },
  correlations: { label: 'Матрица трат', title: 'Матрица связей сфер трат', icon: Grid3x3 },
  validation: { label: 'Валидация ML', title: 'Валидация моделей', icon: FlaskConical },
};
export type Page = keyof typeof pages;
export const pageIds = Object.keys(pages) as Page[];
export const pageHref = (page: Page) => `#/${page}`;

function subscribe(onChange: () => void) {
  window.addEventListener('hashchange', onChange);
  return () => window.removeEventListener('hashchange', onChange);
}

function readPage(): Page {
  const key = window.location.hash.slice(2);
  return pageIds.find((page) => page === key) ?? 'overview';
}

export const usePage = () => useSyncExternalStore(subscribe, readPage);
