import { useCallback, useEffect, useMemo, useState } from 'react';
import { ConfigProvider, theme as antTheme } from 'antd';
import { createTheme, ThemeProvider } from '@mui/material/styles';
import Button from '@mui/material/Button';
import CircularProgress from '@mui/material/CircularProgress';
import { DashboardShell } from './components/DashboardShell';
import { DashboardToolbar } from './components/DashboardToolbar';
import { DatasetManagerModal } from './components/DatasetManagerModal';
import { BudgetView, PortfolioMetrics, PortfolioOverview } from './components/PortfolioOverview';
import { OffersTab } from './components/OffersTab';
import { SegmentsTab } from './components/SegmentsTab';
import { RatesTab } from './components/RatesTab';
import { CorrelationsTab } from './components/CorrelationsTab';
import { ValidationTab } from './components/ValidationTab';
import { setFilter, setTheme, themeStorageKey, useWorkspace, useWorkspaceDispatch } from './state/workspace';
import { usePage, type Page } from './features/navigation';
import { useDashboard } from './features/useDashboard';
import { comparableTurnoverCurve, filterPortfolio, summarizePortfolio } from './features/portfolio';
import type { DashboardData } from './types/dashboard';

function DashboardView({ data, page }: { data: DashboardData; page: Page }) {
  const segments = useWorkspace((state) => state.segments);
  const categories = useWorkspace((state) => state.categories);
  const filtered = useMemo(() => filterPortfolio(data, segments, categories), [data, segments, categories]);
  const summary = useMemo(() => summarizePortfolio(filtered.offers, filtered.segments), [filtered]);
  const curve = useMemo(() => comparableTurnoverCurve(filtered.offers, filtered.rates), [filtered]);
  switch (page) {
    case 'overview': return <PortfolioOverview summary={summary} limit={data.budget_limit_rub} curve={curve} />;
    case 'offers': return <div className="view-stack"><PortfolioMetrics summary={summary} /><OffersTab filteredOffers={filtered.offers} filteredSegments={filtered.segments} /></div>;
    case 'segments': return <SegmentsTab filteredSegments={filtered.segments} filteredUsers={filtered.users} />;
    case 'economics': return <div className="view-stack"><BudgetView summary={summary} limit={data.budget_limit_rub} /><RatesTab filteredRates={filtered.rates} /></div>;
    case 'correlations': return <CorrelationsTab categories={data.categories} correlations={data.category_correlations} />;
    case 'validation': return <div className="view-stack"><p className="muted methodology">Валидация за июль–сентябрь 2025 показана для всех данных, независимо от фильтров квартала.</p><ValidationTab policyComparison={data.policy_val_comparison} kSweep={data.k_sweep}
      stackingWeights={data.stacking_weights} featureImportance={data.feature_importance} /></div>;
  }
}

export function App() {
  const { state, retry } = useDashboard();
  const [datasetOpen, setDatasetOpen] = useState(false);
  const page = usePage();
  const mode = useWorkspace((value) => value.mode);
  const dispatch = useWorkspaceDispatch();
  const mui = useMemo(() => createTheme({
    palette: { mode, primary: { main: mode === 'dark' ? '#ffe32b' : '#795800', contrastText: mode === 'dark' ? '#101010' : '#fff' } },
    typography: { fontFamily: 'Onest Variable, sans-serif', button: { textTransform: 'none', fontWeight: 500 } },
  }), [mode]);

  useEffect(() => {
    document.documentElement.dataset.theme = mode;
    try { localStorage.setItem(themeStorageKey, mode); } catch { /* Theme remains available for this session. */ }
  }, [mode]);
  useEffect(() => { window.scrollTo({ top: 0, left: 0 }); }, [page]);
  const handleDatasetUpdated = useCallback(() => {
    dispatch(setFilter({ key: 'segments', selection: null }));
    dispatch(setFilter({ key: 'categories', selection: null }));
    retry();
  }, [dispatch, retry]);

  return (
    <ThemeProvider theme={mui}>
      <ConfigProvider theme={{
        algorithm: mode === 'dark' ? antTheme.darkAlgorithm : antTheme.defaultAlgorithm,
        token: { colorPrimary: mode === 'dark' ? '#ffe32b' : '#795800', fontFamily: 'Onest Variable, sans-serif', borderRadius: 10 },
        components: { Checkbox: { colorWhite: mode === 'dark' ? '#101010' : '#ffffff' } },
      }}>
        <DashboardShell page={page} mode={mode} onThemeChange={(value) => dispatch(setTheme(value))}
          onOpenDataset={() => setDatasetOpen(true)}
          toolbar={state.status === 'ready' && <DashboardToolbar data={state.data} page={page} />}>
          {state.status === 'ready' && <DashboardView data={state.data} page={page} />}
          {state.status === 'loading' && <div className="workspace-status" role="status"><CircularProgress size={24} />Загрузка аналитики…</div>}
          {state.status === 'error' && <div className="workspace-status" role="alert">Не удалось загрузить данные модели.<Button variant="outlined" onClick={retry}>Повторить</Button></div>}
        </DashboardShell>
        <DatasetManagerModal
          open={datasetOpen}
          onClose={() => setDatasetOpen(false)}
          onDatasetUpdated={handleDatasetUpdated}
        />
      </ConfigProvider>
    </ThemeProvider>
  );
}
