import { useMemo, useState } from 'react';
import type { CategoryCorrelations, CategoryItem } from '../types/dashboard';

interface Props {
  categories: CategoryItem[];
  correlations?: CategoryCorrelations | null;
}

function heatLevel(value: number, isDiagonal: boolean): string {
  if (isDiagonal) return 'r0';
  const abs = Math.abs(value);
  if (abs >= 0.65) return 'r3';
  if (abs >= 0.4) return 'r2';
  if (abs >= 0.2) return 'r1';
  return 'r0';
}

export function CorrelationsTab({ categories, correlations }: Props) {
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const catMap = useMemo(() => {
    const map = new Map<number, CategoryItem>();
    categories.forEach((c) => map.set(c.category_id, c));
    return map;
  }, [categories]);

  const topPairs = useMemo(() => {
    if (!correlations) return [];
    const { category_ids: ids, matrix } = correlations;
    const pairs: Array<{ aId: number; bId: number; aName: string; bName: string; r: number }> = [];
    for (let i = 0; i < ids.length; i += 1) {
      for (let j = i + 1; j < ids.length; j += 1) {
        const r = matrix[i]?.[j] ?? 0;
        pairs.push({
          aId: ids[i],
          bId: ids[j],
          aName: catMap.get(ids[i])?.name ?? `Категория ${ids[i]}`,
          bName: catMap.get(ids[j])?.name ?? `Категория ${ids[j]}`,
          r,
        });
      }
    }
    return pairs.sort((x, y) => Math.abs(y.r) - Math.abs(x.r)).slice(0, 10);
  }, [correlations, catMap]);

  if (!correlations || !correlations.category_ids.length) {
    return (
      <div className="panel">
        <div className="empty-state">
          Матрица связей сфер трат пока не рассчитана для этой версии датасета.
        </div>
      </div>
    );
  }

  const { category_ids: ids, matrix } = correlations;
  const focusedNeighbors = useMemo(() => {
    if (selectedId === null) return [];
    const idx = ids.indexOf(selectedId);
    if (idx < 0) return [];
    return ids
      .map((cid, j) => ({
        id: cid,
        name: catMap.get(cid)?.name ?? `Категория ${cid}`,
        r: matrix[idx]?.[j] ?? 0,
      }))
      .filter((item) => item.id !== selectedId)
      .sort((a, b) => Math.abs(b.r) - Math.abs(a.r))
      .slice(0, 6);
  }, [selectedId, ids, matrix, catMap]);

  return (
    <div className="view-stack">
      <div className="panel-grid-2">
        <article className="panel">
          <h3 className="panel-title">Топ-10 связанных сфер трат (Спирмен)</h3>
          <p className="panel-desc">Какие категории чаще всего растут вместе у одного клиента</p>
          <ul className="corr-pairs-list">
            {topPairs.map((pair) => (
              <li key={`${pair.aId}-${pair.bId}`} className="corr-pair-row">
                <span>{pair.aName} ↔ {pair.bName}</span>
                <span className="badge-rate">{pair.r >= 0 ? `+${pair.r.toFixed(2)}` : pair.r.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </article>

        <article className="panel">
          <h3 className="panel-title">
            {selectedId !== null
              ? `Связи для: ${catMap.get(selectedId)?.name ?? `Категория ${selectedId}`}`
              : 'Выберите категорию в таблице ниже'}
          </h3>
          <p className="panel-desc">
            Нажмите на строку матрицы, чтобы увидеть 6 самых сильных смежных категорий
          </p>
          {focusedNeighbors.length > 0 ? (
            <ul className="corr-pairs-list">
              {focusedNeighbors.map((item) => (
                <li key={item.id} className="corr-pair-row">
                  <span>{item.name}</span>
                  <span className="badge-rate">{item.r >= 0 ? `+${item.r.toFixed(2)}` : item.r.toFixed(2)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted">Кликните по названию любой категории в левом столбце матрицы.</p>
          )}
        </article>
      </div>

      <article className="panel">
        <h3 className="panel-title">Матрица корреляций сфер трат ({ids.length} × {ids.length})</h3>
        <p className="panel-desc">
          Корреляция Спирмена между суммарными расходами клиентов по категориям (от −1 до +1)
        </p>
        <div className="table-wrap" tabIndex={0} role="region" aria-label="Матрица корреляций сфер трат">
          <table className="heatmap-table corr-matrix-table">
            <thead>
              <tr>
                <th className="row-head">Категория</th>
                {ids.map((cid) => (
                  <th key={cid} title={catMap.get(cid)?.name}>
                    <span className="corr-col-label">{catMap.get(cid)?.name ?? cid}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ids.map((rowId, i) => {
                const rowName = catMap.get(rowId)?.name ?? `${rowId}`;
                const isSelected = selectedId === rowId;
                return (
                  <tr key={rowId}>
                    <th className="row-head">
                      <button
                        type="button"
                        className={`corr-row-btn${isSelected ? ' active' : ''}`}
                        onClick={() => setSelectedId(isSelected ? null : rowId)}
                      >
                        {rowName}
                      </button>
                    </th>
                    {ids.map((colId, j) => {
                      const val = matrix[i]?.[j] ?? 0;
                      const isDiag = i === j;
                      const colName = catMap.get(colId)?.name ?? `${colId}`;
                      return (
                        <td key={colId}>
                          <div
                            className={`heat-cell corr-cell ${heatLevel(val, isDiag)}`}
                            title={`${rowName} ↔ ${colName}: ${val.toFixed(2)}`}
                          >
                            {isDiag ? '1.0' : val.toFixed(2)}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  );
}
