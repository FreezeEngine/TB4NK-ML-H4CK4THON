import React, { useEffect, useMemo, useState } from 'react';
import { BarChart3, FlaskConical, Layers, TrendingUp } from 'lucide-react';
import { DashboardData } from './types/dashboard';
import { FilterSidebar } from './components/FilterSidebar';
import { KpiGrid } from './components/KpiGrid';
import { OffersTab } from './components/OffersTab';
import { SegmentsTab } from './components/SegmentsTab';
import { RatesTab } from './components/RatesTab';
import { ValidationTab } from './components/ValidationTab';

type TabKey = 'offers' | 'segments' | 'rates' | 'validation';

export const App: React.FC = () => {
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>('offers');
  const [selectedSegmentIds, setSelectedSegmentIds] = useState<number[]>([]);
  const [selectedCategoryIds, setSelectedCategoryIds] = useState<number[]>([]);

  useEffect(() => {
    fetch('/data/dashboard_data.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<DashboardData>;
      })
      .then((json) => {
        setData(json);
        setSelectedSegmentIds(json.segments.map((s) => s.segment_id));
        setSelectedCategoryIds(json.categories.map((c) => c.category_id));
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const filteredOffers = useMemo(() => {
    if (!data) return [];
    const segSet = new Set(selectedSegmentIds);
    const catSet = new Set(selectedCategoryIds);
    return data.offers.filter((o) => segSet.has(o.segment_id) && catSet.has(o.category_id));
  }, [data, selectedSegmentIds, selectedCategoryIds]);

  const filteredSegments = useMemo(() => {
    if (!data) return [];
    const segSet = new Set(selectedSegmentIds);
    return data.segments.filter((s) => segSet.has(s.segment_id));
  }, [data, selectedSegmentIds]);

  const filteredRates = useMemo(() => {
    if (!data) return [];
    const segSet = new Set(selectedSegmentIds);
    const catSet = new Set(selectedCategoryIds);
    return data.rates.filter((r) => segSet.has(r.segment_id) && catSet.has(r.category_id));
  }, [data, selectedSegmentIds, selectedCategoryIds]);

  if (error) {
    return <div className="empty-state">Ошибка загрузки данных дашборда: {error}</div>;
  }

  if (!data) {
    return <div className="empty-state">Загрузка аналитического дашборда...</div>;
  }

  return (
    <div className="app-shell">
      <FilterSidebar
        segments={data.segments}
        categories={data.categories}
        selectedSegmentIds={selectedSegmentIds}
        selectedCategoryIds={selectedCategoryIds}
        budgetLimitRub={data.budget_limit_rub}
        onChangeSegments={setSelectedSegmentIds}
        onChangeCategories={setSelectedCategoryIds}
      />

      <main className="main-area">
        <header className="page-header">
          <div>
            <h1 className="page-title">Подбор персонального кэшбэка по сегментам</h1>
            <p className="page-subtitle">
              Стекинг моделей (GLM + LightGBM + CatBoost) → 11 гибридных сегментов → оптимизация бюджета 0.25% на октябрь–декабрь 2025
            </p>
          </div>
        </header>

        <KpiGrid
          filteredOffers={filteredOffers}
          filteredSegments={filteredSegments}
          budgetLimitRub={data.budget_limit_rub}
        />

        <nav className="tab-bar" aria-label="Разделы дашборда">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'offers' ? 'active' : ''}`}
            onClick={() => setActiveTab('offers')}
          >
            <BarChart3 size={16} />
            Предложения и бюджет
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'segments' ? 'active' : ''}`}
            onClick={() => setActiveTab('segments')}
          >
            <Layers size={16} />
            Портрет сегментов
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'rates' ? 'active' : ''}`}
            onClick={() => setActiveTab('rates')}
          >
            <TrendingUp size={16} />
            Экономика ставок
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'validation' ? 'active' : ''}`}
            onClick={() => setActiveTab('validation')}
          >
            <FlaskConical size={16} />
            Валидация ML
          </button>
        </nav>

        {activeTab === 'offers' && (
          <OffersTab filteredOffers={filteredOffers} filteredSegments={filteredSegments} />
        )}
        {activeTab === 'segments' && <SegmentsTab filteredSegments={filteredSegments} />}
        {activeTab === 'rates' && <RatesTab filteredRates={filteredRates} />}
        {activeTab === 'validation' && (
          <ValidationTab
            policyComparison={data.policy_val_comparison}
            kSweep={data.k_sweep}
            stackingWeights={data.stacking_weights}
            featureImportance={data.feature_importance}
          />
        )}
      </main>
    </div>
  );
};
