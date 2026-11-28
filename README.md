# Персональный кэшбэк: ML-пайплайн, сегментация и оптимизация бюджета

Воспроизводимое решение кейса **Т-Банк × ВШЭ** по подбору категорий и ставок кэшбэка для сегментов клиентов банка на Q4 2025 (`2025-10..2025-12`) при жёстком бюджетном ограничении `0.25%` от органического оборота (`383 128.15 ₽`).

**Для команды дашборда:** [пользовательский сценарий и проверка удобства](team-analysis/DASHBOARD.md) · [аналитическое обоснование и воспроизведение](team-analysis/README.md) · [агрегированные результаты](team-analysis/results/).

## Структура проекта

```text
ml_hackaton/
├── hackathon_cashback/       # Исходные данные кейса (read-only)
├── final_data/               # Чистые point-in-time датасеты без утечек
├── outputs/                  # Артефакты обучения, OPE-метрики, портреты сегментов
├── src/
│   ├── build_dataset.py      # Сборка витрины без утечек (2024 органика + 2025 train/val + Q4 inf)
│   ├── verify_dataset.py     # Автотесты целостности, бюджета и отсутствия утечек
│   ├── models.py             # Baseline LightGBM Tweedie + Offset-GLM + Monotonic LGBM + CatBoost + Propensity
│   ├── evaluation.py         # Валидация моделей и Off-Policy Evaluation (DM / SNIPS / DR-OPE + 32-run bootstrap)
│   ├── segmentation.py       # Demo K-Means, Uplift-Aware Clustering (Meituan-style + EM), Policy Tree
│   ├── optimizer.py          # Точный целочисленный MILP (scipy.optimize.milp / HiGHS) + Individual benchmark
│   └── run_pipeline.py       # Полный end-to-end запуск пайплайна -> submission.csv
├── dashboard/
│   └── app.py                # Интерактивный дашборд (Streamlit + Plotly)
└── submission.csv            # Итоговый файл предложений (проверен check_submission.py)
```

## Воспроизведение (3 команды)

```bash
# 1. Сборка и проверка чистых датасетов (final_data/)
python src/build_dataset.py
python src/verify_dataset.py

# 2. Обучение моделей, OPE-валидация на Q3 2025, сегментация, MILP и генерация submission.csv
python src/run_pipeline.py

# 3. Проверка формата и бюджета официальным скриптом
python hackathon_cashback/check_submission.py submission.csv --data hackathon_cashback

# 4. Запуск интерактивного дашборда
streamlit run dashboard/app.py
```

## Архитектура решения
1. **Прогноз базовой органики** $\hat{\mu}_0(u, c)$: LightGBM Tweedie (`p=1.5`) + калиброванный бленд с эмпирически сглаженной историей + отдельная cold-start модель для `user_id = 199` и демпфирование для оттока.
2. **Оценка каузального аплифта** $\hat{u}(u, c, r)$: ансамбль трёх семейств — **Parametric Offset-GLM** (насыщающаяся кривая Хилла $r/(r+K)$), **Monotonic Offset-LightGBM** (Poisson loss с `init_score = log(mu0)`) и **Monotonic Offset-CatBoost** + оценка межмодельной неопределённости $\text{SE}$ для робастной оптимизации.
3. **Decision-Focused Сегментация (Meituan-style + EM):** выделение операционных сегментов (`Отток` и `Cold-Start`), кластеризация активных клиентов в пространстве ожидаемой прибыли/ROI и итеративное EM-уточнение границ сегментов + дистилляция в дерево решений глубины 4 для $O(N)$ масштабирования на десятки миллионов клиентов.
4. **Точная оптимизация (MILP):** `scipy.optimize.milp` (HiGHS) глобально выбирает до 3 категорий и ставки `{1%, 2%, 3%, ...}` на каждый сегмент, максимизируя робастный ожидаемый Score при точном соблюдении бюджета `≤ 383 128.15 ₽`.
