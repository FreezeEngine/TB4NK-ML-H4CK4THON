# Персональный кэшбэк — React + TypeScript MVP Дашборд

Интерактивный дашборд на **React 19 + TypeScript + Vite + Recharts**.

## Быстрый старт

```bash
cd dashboard-web
npm install
npm run dev
```

Откроется на `http://localhost:5173`.

## Обновление данных из ML-пайплайна

После пересчёта моделей (`python src/run_pipeline.py`) достаточно обновить JSON-бандл одной командой из корня репозитория:

```bash
python src/export_dashboard_json.py
```

Он соберёт актуальный `public/data/dashboard_data.json` из таблиц `outputs/`.

## Структура
- `src/types/dashboard.ts` — строгие TypeScript-интерфейсы всех таблиц
- `src/components/FilterSidebar.tsx` — пресеты и мультифильтры по сегментам и категориям
- `src/components/KpiGrid.tsx` — 6 динамических KPI (включая раздельные `Score (70% КБ)`, `Прямой P&L (100% КБ)` и `Расчётный бюджет`)
- `src/components/OffersTab.tsx` — матрица «Сегмент × Категория», бюджет/Score/P&L по категориям, таблица предложений
- `src/components/SegmentsTab.tsx` — карта сегментов, поведенческий профиль трат, сводная таблица
- `src/components/RatesTab.tsx` — кривая реакции и экономика ставок `1–10%`
- `src/components/ValidationTab.tsx` — валидация стратегий, выбор числа сегментов `K`, веса стекинга и важность признаков
