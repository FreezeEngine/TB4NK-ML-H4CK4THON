"""
MVP Interactive Dashboard (Streamlit + Plotly) for the T-Bank x HSE Cashback Hackathon.
Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "final_data"
OUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Персональный кэшбэк — MVP Дашборд",
    page_icon="💳",
    layout="wide",
)


@st.cache_data
def load_artifacts():
    report = json.loads((OUT_DIR / "metrics_report.json").read_text(encoding="utf-8"))
    meta = json.loads((DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    seg_summary = pd.read_csv(OUT_DIR / "segment_summary.csv", sep=";")
    seg_offers = pd.read_csv(OUT_DIR / "segment_offers.csv", sep=";")
    seg_rates = pd.read_csv(OUT_DIR / "segment_category_rates.csv", sep=";")
    user_segs = pd.read_parquet(OUT_DIR / "user_segments.parquet")
    cats = pd.read_parquet(DATA_DIR / "categories_clean.parquet")
    imp = pd.read_csv(OUT_DIR / "uplift_feature_importance.csv")
    return report, meta, seg_summary, seg_offers, seg_rates, user_segs, cats, imp


report, meta, seg_summary, seg_offers, seg_rates, user_segs, cats, imp = load_artifacts()
BUDGET_LIMIT = float(meta["budget"]["quarterly_budget_025_rub"])

# --- SIDEBAR FILTERS ---
st.sidebar.title("🎛️ Фильтры дашборда")

all_seg_names = seg_summary["segment_name"].tolist()
seg_preset = st.sidebar.radio(
    "Быстрый выбор сегментов",
    options=["Все 11 сегментов", "Только с кэшбэком (9)", "Без кэшбэка (2)"],
    index=0,
)
if seg_preset == "Только с кэшбэком (9)":
    default_segs = seg_summary.loc[seg_summary["n_offers_assigned"] > 0, "segment_name"].tolist()
elif seg_preset == "Без кэшбэка (2)":
    default_segs = seg_summary.loc[seg_summary["n_offers_assigned"] == 0, "segment_name"].tolist()
else:
    default_segs = all_seg_names

selected_segs = st.sidebar.multiselect(
    "Сегменты клиентов",
    options=all_seg_names,
    default=default_segs,
)

all_cat_names = cats.sort_values("m_c", ascending=False)["name"].tolist()
selected_cats = st.sidebar.multiselect(
    "Категории покупок",
    options=all_cat_names,
    default=all_cat_names,
)

st.sidebar.divider()
st.sidebar.markdown(
    """
**Экономика кейса (Q4: Окт–Дек 2025):**
- **Score** = `m_c × ΔS − 0.7 × КБ` *(λ = 0.3)*
- **Прямой P&L** = `m_c × ΔS − 1.0 × КБ`
- **Бюджет** = `ставка × 3 × s0_2024`
- **Лимит бюджета (0.25%):** `383 128 ₽`
"""
)

sel_seg_ids = seg_summary.loc[seg_summary["segment_name"].isin(selected_segs), "segment_id"].tolist()
sel_cat_ids = cats.loc[cats["name"].isin(selected_cats), "category_id"].tolist()

# Filtered tables
f_offers = seg_offers[
    seg_offers["segment_id"].isin(sel_seg_ids) & seg_offers["category_id"].isin(sel_cat_ids)
].copy()
f_rates = seg_rates[
    seg_rates["segment_id"].isin(sel_seg_ids) & seg_rates["category_id"].isin(sel_cat_ids)
].copy()
f_users = user_segs[user_segs["segment_id"].isin(sel_seg_ids)].copy()
f_seg_sum = seg_summary[seg_summary["segment_id"].isin(sel_seg_ids)].copy()

# --- HEADER & KPI CARDS ---
st.title("💳 Персональный кэшбэк по сегментам (Q4 2025: Окт–Дек)")
st.caption(
    "Baseline LightGBM + Стекинг 4 моделей (GLM + LGBM + CatBoost) → "
    "Двухуровневая гибридная сегментация (11 сегментов) → Точный оптимизатор бюджета (0.25%)"
)

tot_score = float(f_offers["V_mean"].sum())
tot_delta = float(f_offers["delta_spend"].sum())
tot_cb = float(f_offers["expected_cb"].sum())
tot_direct_pnl = float(f_offers["direct_pnl_rub"].sum()) if "direct_pnl_rub" in f_offers.columns else (tot_score - 0.3 * tot_cb)
tot_bud = float(f_offers["C_bud"].sum())
covered_users = int(f_users[f_users["segment_id"].isin(f_offers["segment_id"].unique())]["user_id"].nunique())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Прогнозный Score (70% КБ)", f"{tot_score:+,.0f} ₽")
c2.metric("Прямой P&L банка (100% КБ)", f"{tot_direct_pnl:+,.0f} ₽")
c3.metric("Расчётный бюджет (2024)", f"{tot_bud:,.0f} ₽", f"{100 * tot_bud / BUDGET_LIMIT:.1f}% лимита")
c4.metric("Прирост оборота ΔS", f"{tot_delta:+,.0f} ₽")
c5.metric("Прогноз выплат кэшбэка", f"{tot_cb:,.0f} ₽")
c6.metric("Клиентов с акцией", f"{covered_users:,} / {len(f_users):,}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Предложения и Бюджет",
    "👥 Портрет сегментов",
    "📈 Экономика ставок (1–10%)",
    "🧪 Валидация ML и Масштабирование",
])

# === TAB 1: OFFERS MATRIX & BUDGET ALLOCATION ===
with tab1:
    col_l, col_r = st.columns([1.3, 1.0])
    with col_l:
        st.subheader("Матрица назначений: Сегмент × Категория")
        if len(f_offers) > 0:
            piv_rate = f_offers.pivot_table(
                index="segment_name", columns="name", values="rate_pct", aggfunc="max"
            ).fillna(0)
            piv_val = f_offers.pivot_table(
                index="segment_name", columns="name", values="V_mean", aggfunc="sum"
            ).fillna(0)
            text_mat = np.empty(piv_rate.shape, dtype=object)
            r_vals = piv_rate.to_numpy()
            v_vals = piv_val.to_numpy()
            for i in range(r_vals.shape[0]):
                for j in range(r_vals.shape[1]):
                    text_mat[i, j] = f"{int(r_vals[i, j])}%<br>({v_vals[i, j]/1e3:+.1f}k₽)" if r_vals[i, j] > 0 else ""

            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=r_vals,
                    x=piv_rate.columns.tolist(),
                    y=piv_rate.index.tolist(),
                    text=text_mat,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    zmin=0,
                    zmax=3,
                    colorbar=dict(title="Ставка %"),
                )
            )
            fig_hm.update_layout(height=460, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_hm, width="stretch")
        else:
            st.info("Нет выбранных предложений для текущей комбинации фильтров.")

    with col_r:
        st.subheader("Бюджет, Score и Прямой P&L по категориям")
        if len(f_offers) > 0:
            by_cat = f_offers.groupby("name", as_index=False).agg(
                budget_rub=("C_bud", "sum"),
                score_rub=("V_mean", "sum"),
                direct_pnl=("direct_pnl_rub", "sum"),
            ).sort_values("score_rub", ascending=True)
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(y=by_cat["name"], x=by_cat["budget_rub"], name="Бюджет (2024)", orientation="h", marker_color="#636EFA"))
            fig_bar.add_trace(go.Bar(y=by_cat["name"], x=by_cat["score_rub"], name="Score (70% КБ)", orientation="h", marker_color="#00CC96"))
            fig_bar.add_trace(go.Bar(y=by_cat["name"], x=by_cat["direct_pnl"], name="Прямой P&L (100% КБ)", orientation="h", marker_color="#EF553B"))
            fig_bar.update_layout(barmode="group", height=460, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Рубли за Q4")
            st.plotly_chart(fig_bar, width="stretch")

    st.subheader("Детальная таблица назначенных условий")
    if len(f_offers) > 0:
        show_cols = ["segment_name", "name", "rate_pct", "m_c", "n_users", "delta_spend", "expected_cb", "C_bud", "V_mean", "direct_pnl_rub"]
        st.dataframe(
            f_offers[show_cols].rename(columns={
                "segment_name": "Сегмент", "name": "Категория", "rate_pct": "Ставка %",
                "m_c": "Маржа m_c", "n_users": "Клиентов", "delta_spend": "Δ Оборот (₽)",
                "expected_cb": "Кэшбэк (₽)", "C_bud": "Бюджет (₽)",
                "V_mean": "Score (₽)", "direct_pnl_rub": "Прямой P&L (₽)",
            }),
            width="stretch",
            hide_index=True,
        )

# === TAB 2: SEGMENT PORTRAITS ===
with tab2:
    st.subheader("Сравнение 11 выделенных сегментов")
    if len(f_seg_sum) > 0:
        c_a, c_b = st.columns(2)
        with c_a:
            fig_sc = px.scatter(
                f_seg_sum,
                x="mean_elast_2pct",
                y="median_income_k",
                size="n_users",
                color="expected_score_rub",
                hover_name="segment_name",
                hover_data=["salary_share_pct", "mean_age", "assigned_offers", "budget_used_rub"],
                color_continuous_scale="Viridis",
                labels={
                    "mean_elast_2pct": "Средняя реакция при 2% (%)",
                    "median_income_k": "Медианный доход (тыс. ₽/год)",
                    "expected_score_rub": "Score (₽)",
                },
                title="Карта сегментов: Доход vs Реакция (размер = число клиентов)",
            )
            st.plotly_chart(fig_sc, width="stretch")

        with c_b:
            prof_cols = ["sh_travel_pct", "sh_dining_pct", "sh_auto_pct", "sh_fashion_pct", "sh_digital_pct"]
            prof_labels = {
                "sh_travel_pct": "Путешествия",
                "sh_dining_pct": "Кафе и рестораны",
                "sh_auto_pct": "Авто и АЗС",
                "sh_fashion_pct": "Одежда и красота",
                "sh_digital_pct": "Цифра и досуг",
            }
            prof_df = f_seg_sum[["segment_name"] + prof_cols].melt(
                id_vars="segment_name", var_name="Направление", value_name="Доля трат (%)"
            )
            prof_df["Направление"] = prof_df["Направление"].map(prof_labels)
            fig_prof = px.bar(
                prof_df,
                y="segment_name",
                x="Доля трат (%)",
                color="Направление",
                orientation="h",
                title="Поведенческий профиль трат по сегментам (%)",
            )
            fig_prof.update_layout(barmode="stack")
            st.plotly_chart(fig_prof, width="stretch")

        if len(f_users) > 0:
            c_c, c_d = st.columns(2)
            with c_c:
                fig_age = px.histogram(
                    f_users, x="age_at_window_end", color="segment_name", nbins=25,
                    labels={"age_at_window_end": "Возраст", "segment_name": "Сегмент"},
                    title="Распределение возраста в выбранных сегментах",
                )
                st.plotly_chart(fig_age, width="stretch")
            with c_d:
                fig_inc = px.box(
                    f_users, y="segment_name", x="income_rub_year_imp",
                    labels={"income_rub_year_imp": "Годовой доход (₽)", "segment_name": "Сегмент"},
                    title="Распределение годового дохода по сегментам",
                )
                fig_inc.update_xaxes(type="log")
                st.plotly_chart(fig_inc, width="stretch")

        st.dataframe(
            f_seg_sum[[
                "segment_name", "n_users", "mean_age", "median_income_k", "salary_share_pct",
                "mean_elast_2pct", "assigned_offers", "expected_score_rub", "direct_pnl_rub",
                "budget_used_rub", "segment_description",
            ]].rename(columns={
                "segment_name": "Сегмент", "n_users": "Клиентов", "mean_age": "Ср. возраст",
                "median_income_k": "Мед. доход (k₽)", "salary_share_pct": "Зарпл. %",
                "mean_elast_2pct": "Реакция 2% (%)", "assigned_offers": "Условия кэшбэка",
                "expected_score_rub": "Score (₽)", "direct_pnl_rub": "Прямой P&L (₽)",
                "budget_used_rub": "Бюджет (₽)", "segment_description": "Описание",
            }),
            width="stretch",
            hide_index=True,
        )

# === TAB 3: DOSE-RESPONSE & RATE ECONOMICS ===
with tab3:
    st.subheader("Экономика ставок (1%–10%): почему 1–3% дают плюс, а 5–10% убыточны")
    if len(f_rates) > 0:
        by_rate = f_rates.groupby("rate_pct", as_index=False).agg(
            mean_uplift_pct=("mean_uplift_pct", "mean"),
            total_delta_spend=("total_delta_spend_rub", "sum"),
            total_cb=("total_expected_cb_rub", "sum"),
            total_score=("total_expected_score_rub", "sum"),
            total_direct_pnl=("total_direct_pnl_rub", "sum"),
        )
        c1, c2 = st.columns(2)
        with c1:
            fig_u = px.line(
                by_rate, x="rate_pct", y="mean_uplift_pct", markers=True,
                labels={"rate_pct": "Ставка кэшбэка (%)", "mean_uplift_pct": "Средний рост трат (%)"},
                title="Кривая реакции (Dose-Response): насыщение после 5%",
            )
            st.plotly_chart(fig_u, width="stretch")
        with c2:
            fig_p = go.Figure()
            fig_p.add_trace(go.Bar(x=by_rate["rate_pct"].astype(str) + "%", y=by_rate["total_score"], name="Прогнозный Score (70% КБ)", marker_color="#00CC96"))
            fig_p.add_trace(go.Bar(x=by_rate["rate_pct"].astype(str) + "%", y=by_rate["total_direct_pnl"], name="Прямой P&L (100% КБ)", marker_color="#EF553B"))
            fig_p.update_layout(barmode="group", xaxis_title="Ставка кэшбэка", yaxis_title="Рубли за Q4", title="Score vs Прямой P&L по ставкам для выбранного среза")
            st.plotly_chart(fig_p, width="stretch")
    else:
        st.info("Выберите хотя бы один сегмент и одну категорию.")

# === TAB 4: VALIDATION, STACKING & SCALING ===
with tab4:
    st.subheader("Сравнение подходов на валидации (июль–сентябрь 2025)")
    comp_rows = [{"Стратегия": k, **v} for k, v in report["policy_val_comparison"].items()]
    comp_df = pd.DataFrame(comp_rows)

    c1, c2 = st.columns(2)
    with c1:
        fig_comp = px.bar(
            comp_df,
            x="Стратегия",
            y=["dm_score_rub", "dr_score_rub"],
            barmode="group",
            labels={"value": "Оценка Score за 3 мес. (₽)", "variable": "Метод оценки"},
            title="Сравнение стратегий (Direct Method vs Doubly Robust OPE)",
        )
        fig_comp.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_comp, width="stretch")

    with c2:
        k_df = pd.DataFrame(report["segmentation_justification_k_sweep"])
        fig_k = go.Figure()
        fig_k.add_trace(go.Scatter(x=k_df["K_total"], y=k_df["expected_score_rub"], mode="lines+markers", name="Прогнозный Score (₽)"))
        fig_k.add_trace(go.Scatter(x=k_df["K_total"], y=k_df["tree_fidelity"] * 100000, mode="lines+markers", name="Точность дерева правил (×100k)", yaxis="y2"))
        fig_k.update_layout(
            title="Обоснование числа макро-сегментов K",
            xaxis_title="Число макро-сегментов K",
            yaxis=dict(title="Прогнозный Score (₽)"),
            yaxis2=dict(title="Точность дерева (×100k)", overlaying="y", side="right"),
        )
        st.plotly_chart(fig_k, width="stretch")

    c3, c4 = st.columns([1.4, 1.0])
    with c3:
        st.subheader("Важность признаков Uplift-модели (LightGBM Gain)")
        fig_imp = px.bar(
            imp.head(15).sort_values("importance_gain", ascending=True),
            x="importance_gain", y="feature", orientation="h",
            labels={"importance_gain": "Gain", "feature": "Признак"},
        )
        st.plotly_chart(fig_imp, width="stretch")
    with c4:
        st.subheader("Веса стекинга (полный 2025)")
        w_df = pd.DataFrame([
            {"Модель": k.upper(), "Вес (%)": round(v * 100, 1)}
            for k, v in report["stacking_full_weights"].items()
        ])
        fig_w = px.bar(w_df, x="Модель", y="Вес (%)", text="Вес (%)", title="Мета-модель 2-го уровня")
        st.plotly_chart(fig_w, width="stretch")

    st.dataframe(comp_df, width="stretch", hide_index=True)
