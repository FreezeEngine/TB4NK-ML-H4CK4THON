import React from 'react';
import { CategoryItem, SegmentSummary } from '../types/dashboard';
import { formatRub } from '../utils/format';

interface FilterSidebarProps {
  segments: SegmentSummary[];
  categories: CategoryItem[];
  selectedSegmentIds: number[];
  selectedCategoryIds: number[];
  budgetLimitRub: number;
  onChangeSegments: (ids: number[]) => void;
  onChangeCategories: (ids: number[]) => void;
}

export const FilterSidebar: React.FC<FilterSidebarProps> = ({
  segments,
  categories,
  selectedSegmentIds,
  selectedCategoryIds,
  budgetLimitRub,
  onChangeSegments,
  onChangeCategories,
}) => {
  const allSegIds = segments.map((s) => s.segment_id);
  const withCbSegIds = segments.filter((s) => s.n_offers_assigned > 0).map((s) => s.segment_id);
  const noCbSegIds = segments.filter((s) => s.n_offers_assigned === 0).map((s) => s.segment_id);
  const allCatIds = categories.map((c) => c.category_id);

  const isSameSet = (a: number[], b: number[]) =>
    a.length === b.length && a.every((v) => b.includes(v));

  const toggleItem = (list: number[], id: number, setter: (ids: number[]) => void) => {
    if (list.includes(id)) {
      setter(list.filter((x) => x !== id));
    } else {
      setter([...list, id]);
    }
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-mark">Т</div>
        <div>
          <p className="brand-title">Персональный кэшбэк</p>
          <p className="brand-sub">Октябрь – декабрь 2025</p>
        </div>
      </div>

      <div className="filter-section">
        <div className="filter-header">
          <h2 className="filter-title">Сегменты ({selectedSegmentIds.length}/{segments.length})</h2>
          <div className="filter-actions">
            <button type="button" className="link-btn" onClick={() => onChangeSegments(allSegIds)}>
              Все
            </button>
            <button type="button" className="link-btn" onClick={() => onChangeSegments([])}>
              Сброс
            </button>
          </div>
        </div>

        <div className="preset-group">
          <button
            type="button"
            className={`preset-btn ${isSameSet(selectedSegmentIds, allSegIds) ? 'active' : ''}`}
            onClick={() => onChangeSegments(allSegIds)}
          >
            Все ({allSegIds.length})
          </button>
          <button
            type="button"
            className={`preset-btn ${isSameSet(selectedSegmentIds, withCbSegIds) ? 'active' : ''}`}
            onClick={() => onChangeSegments(withCbSegIds)}
          >
            С акцией ({withCbSegIds.length})
          </button>
          <button
            type="button"
            className={`preset-btn ${isSameSet(selectedSegmentIds, noCbSegIds) ? 'active' : ''}`}
            onClick={() => onChangeSegments(noCbSegIds)}
          >
            Без ({noCbSegIds.length})
          </button>
        </div>

        <div className="checkbox-list" role="group" aria-label="Фильтр сегментов">
          {segments.map((seg) => (
            <label key={seg.segment_id} className="checkbox-row" title={seg.segment_name}>
              <input
                type="checkbox"
                checked={selectedSegmentIds.includes(seg.segment_id)}
                onChange={() => toggleItem(selectedSegmentIds, seg.segment_id, onChangeSegments)}
              />
              <span className="checkbox-label">{seg.segment_name}</span>
            </label>
          ))}
        </div>
      </div>

      <div className="filter-section">
        <div className="filter-header">
          <h2 className="filter-title">Категории ({selectedCategoryIds.length}/{categories.length})</h2>
          <div className="filter-actions">
            <button type="button" className="link-btn" onClick={() => onChangeCategories(allCatIds)}>
              Все
            </button>
            <button type="button" className="link-btn" onClick={() => onChangeCategories([])}>
              Сброс
            </button>
          </div>
        </div>

        <div className="checkbox-list" role="group" aria-label="Фильтр категорий">
          {categories.map((cat) => (
            <label key={cat.category_id} className="checkbox-row" title={`${cat.name} (m_c = ${(cat.m_c * 100).toFixed(1)}%)`}>
              <input
                type="checkbox"
                checked={selectedCategoryIds.includes(cat.category_id)}
                onChange={() => toggleItem(selectedCategoryIds, cat.category_id, onChangeCategories)}
              />
              <span className="checkbox-label">
                {cat.name} ({(cat.m_c * 100).toFixed(1)}%)
              </span>
            </label>
          ))}
        </div>
      </div>

      <div className="formula-box">
        <p><strong>Score:</strong> m_c × ΔS − 0.7 × КБ (λ = 0.3)</p>
        <p><strong>Прямой P&amp;L:</strong> m_c × ΔS − 1.0 × КБ</p>
        <p><strong>Бюджет:</strong> ставка × 3 × s0_2024</p>
        <p><strong>Лимит (0.25%):</strong> {formatRub(budgetLimitRub)}</p>
      </div>
    </aside>
  );
};
