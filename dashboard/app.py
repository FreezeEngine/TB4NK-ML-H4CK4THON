"""
Interactive Streamlit + Plotly Dashboard for the T-Bank x HSE Cashback Hackathon.
Run with: streamlit run dashboard/app.py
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
    page_title="Персональный кэшбэк — Аналитический дашборд",
    page_icon="💳",
    layout="wide",
)


@st.cache_data
def load_artifacts():
    report = json.loads((OUT_DIR / "metrics_report.json").read_text(encoding="utf-8"))
    meta = json.loads((DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    seg_summary = pd.read_csv(OUT_DIR / "segment_summary.csv", sep=";")
    seg_offers = pd.read_csv(OUT_DIR / "segment_offers.csv", sep=";")
    user_segs = pd.read_parquet(OUT_DIR / "user_segments.parquet")
    vc_q4 = pd.read_parquet(OUT_DIR / "q4_value_cost.parquet")
    cats = pd.read_parquet(DATA_DIR / "categories_clean.parquet")
    imp = pd.read_csv(OUT_DIR / "uplift_feature_importance.csv")
    return report, meta, seg_summary, seg_offers, user_segs, vc_q4, cats, imp


report, meta, seg_summary, seg_offers, user_segs, vc_q4, cats, imp = load_artifacts()
BUDGET_LIMIT = float(meta["budget"]["quarterly_budget_025_rub"])

# --- SIDEBAR FILTERS ---
st.sidebar.title("Фильтры дашборда")
all_seg_names = seg_summary["segment_name"].tolist()
selected_segs = st.sidebar.multiselect(
    "Сегменты клиентов",
    options=all_seg_names,
    default=all_seg_names,
)
all_cat_names = cats.sort_values("m_c", ascending=False)["name"].tolist()
selected_cats = st.sidebar.multiselect(
    "Категории покупок",
    options=all_cat_names,
    default=all_cat_names,
)

sel_seg_ids = seg_summary.loc[seg_summary["segment_name"].isin(selected_segs), "segment_id"].tolist()
sel_cat_ids = cats.loc[cats["name"].isin(selected_cats), "category_id"].tolist()

# Filtered tables
f_offers = seg_offers[
    seg_offers["segment_id"].isin(sel_seg_ids) & seg_offers["category_id"].isin(sel_cat_ids)
].copy()
f_users = user_segs[user_segs["segment_id"].isin(sel_seg_ids)].copy()
f_seg_sum = seg_summary[seg_summary["segment_id"].isin(sel_seg_ids)].copy()

# --- HEADER & KPI CARDS ---
st.title("💳 Персональный кэшбэк по сегментам (Q4 2025: Окт–Дек)")
st.caption(
    "Алгоритм: Baseline LightGBM Tweedie + Ансамбль Uplift (Offset-GLM + Monotonic LightGBM + CatBoost) "
    "→ Uplift-кластеризация (Meituan-style + EM) → Точный MILP-оптимизатор бюджета (0.25%)"
)

tot_score = float(f_offers["V_mean"].sum())
tot_delta = float(f_offers["delta_spend"].sum())
tot_cb = float(f_offers["expected_cb"].sum())
tot_direct_pnl = tot_score - 0.3 * tot_cb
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
    "📈 Экономика ставок (Uplift)",
    "🧪 Валидация ML и Масштабирование",
])

# === TAB 1: OFFERS MATRIX & BUDGET ALLOCATION ===
with tab1:
    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        st.subheader("Матрица назначений: Сегмент × Категория (ставка %)")
        if len(f_offers) > 0:
            piv_rate = f_offers.pivot_table(
                index="segment_name", columns="name", values="rate_pct", aggfunc="max"
            ).fillna(0)
            piv_val = f_offers.pivot_table(
                index="segment_name", columns="name", values="V_mean", aggfunc="sum"
            ).fillna(0)
            text_mat = np.where(
                piv_rate.to_numpy() > 0,
                np.vectorize(lambda r, v: f"{int(r)}%<br>({v/1e3:+.1f}k₽)")(piv_rate.to_numpy(), piv_val.to_numpy()),
                "",
            )
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=piv_rate.to_numpy(),
                    x=piv_rate.columns.tolist(),
                    y=piv_rate.index.tolist(),
                    text=text_mat,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    colorbar=dict(title="Ставка %"),
                )
            )
            fig_hm.update_layout(height=470, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.info("Нет выбранных предложений для текущей комбинации фильтров.")

    with col_r:
        st.subheader("Распределение расчётного бюджета и прибыли")
        if len(f_offers) > 0:
            by_cat = f_offers.groupby("name", as_index=False).agg(
                budget_rub=("C_bud", "sum"),
                score_rub=("V_mean", "sum"),
                delta_spend=("delta_spend", "sum"),
            ).sort_values("score_rub", ascending=True)
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(y=by_cat["name"], x=by_cat["budget_rub"], name="Бюджет (₽)", orientation="h", marker_color="#636EFA"))
            fig_bar.add_trace(go.Bar(y=by_cat["name"], x=by_cat["score_rub"], name="Ожидаемый Score (₽)", orientation="h", marker_color="#00CC96"))
            fig_bar.update_layout(barmode="group", height=470, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Рубли за Q4")
            st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Детальная таблица назначенных условий")
    if len(f_offers) > 0:
        show_cols = ["segment_name", "name", "rate_pct", "m_c", "n_users", "delta_spend", "expected_cb", "C_bud", "V_mean"]
        st.dataframe(
            f_offers[show_cols].rename(columns={
                "segment_name": "Сегмент", "name": "Категория", "rate_pct": "Ставка %",
                "m_c": "Маржа m_c", "n_users": "Клиентов", "delta_spend": "Δ Оборот (₽)",
                "expected_cb": "Кэшбэк (₽)", "C_bud": "Бюджет (₽)", "V_mean": "Score (₽)",
            }),
            use_container_width=True,
            hide_index=True,
        )

# === TAB 2: SEGMENT PORTRAITS ===
with tab2:
    st.subheader("Сравнение выделенных сегментов")
    c_a, c_b = st.columns(2)
    with c_a:
        fig_sc = px.scatter(
            f_seg_sum,
            x="mean_elast_2pct",
            y="median_income_k",
            size="n_users",
            color="expected_score_rub",
            hover_name="segment_name",
            hover_data=["salary_share_pct", "assigned_offers", "budget_used_rub"],
            color_continuous_scale="Viridis",
            labels={
                "mean_elast_2pct": "Средняя эластичность при 2% (%)",
                "median_income_k": "Медианный доход (тыс. ₽/год)",
                "expected_score_rub": "Score (₽)",
            },
            title="Карта сегментов: Доход vs Эластичность (размер = число клиентов)",
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with c_b:
        fig_sal = px.bar(
            f_seg_sum.sort_values("mean_elast_2pct", ascending=True),
            y="segment_name",
            x=["salary_share_pct", "mass_share_pct"],
            barmode="group",
            orientation="h",
            labels={"value": "Доля (%)", "segment_name": "Сегмент", "variable": "Показатель"},
            title="Доля зарплатных и mass-клиентов по сегментам",
        )
        st.plotly_chart(fig_sal, use_container_width=True)

    st.dataframe(f_seg_sum, use_container_width=True, hide_index=True)

# === TAB 3: DOSE-RESPONSE & RATE ECONOMICS ===
with tab3:
    st.subheader("Экономика ставок (1%–10%): почему 1–2% прибыльны, а 5–10% убыточны")
    vc_filt = vc_q4.merge(f_users[["user_id", "segment_name"]], on="user_id", how="inner")
    vc_filt = vc_filt[vc_filt["category_id"].isin(sel_cat_ids)]
    if len(vc_filt) > 0:
        by_rate = vc_filt.groupby("rate_pct", as_index=False).agg(
            mean_uplift_pct=("u_mean", lambda s: 100.0 * s.mean()),
            total_margin_gain=("delta_spend", "sum"),
            total_cb=("expected_cb", "sum"),
            total_score=("V_mean", "sum"),
        )
        c1, c2 = st.columns(2)
        with c1:
            fig_u = px.line(
                by_rate, x="rate_pct", y="mean_uplift_pct", markers=True,
                labels={"rate_pct": "Ставка кэшбэка (%)", "mean_uplift_pct": "Средний аплифт оборота (%)"},
                title="Кривая реакции (Dose-Response): насыщение после 5%",
            )
            st.plotly_chart(fig_u, use_container_width=True)
        with c2:
            fig_p = px.bar(
                by_rate, x="rate_pct", y="total_score",
                color=by_rate["total_score"] > 0,
                color_discrete_map={True: "#00CC96", False: "#EF553B"},
                labels={"rate_pct": "Ставка кэшбэка (%)", "total_score": "Суммарный Score (₽)"},
                title="Чистый эффект банка (Score) по ставкам для выбранного среза",
            )
            fig_p.update_layout(showlegend=False)
            st.plotly_chart(fig_p, use_container_width=True)

# === TAB 4: VALIDATION, OPE & SCALING ===
with tab4:
    st.subheader("Сравнение подходов на валидации Q3 2025 (Off-Policy Evaluation)")
    comp_rows = []
    for k, v in report["policy_val_comparison"].items():
        comp_rows.append({"Стратегия": k, **v})
    comp_df = pd.DataFrame(comp_rows)

    c1, c2 = st.columns(2)
    with c1:
        fig_comp = px.bar(
            comp_df,
            x="Стратегия",
            y=["dm_score_rub", "dr_score_rub"],
            barmode="group",
            labels={"value": "Ожидаемый квартальный Score (₽)", "variable": "Оценка"},
            title="Сравнение моделей и сегментаций (DM vs Doubly Robust OPE)",
        )
        fig_comp.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_comp, use_container_width=True)

    with c2:
        k_df = pd.DataFrame(report["val_k_sweep"])
        fig_k = px.line(
            k_df, x="K_total", y=["dm_score_rub", "dr_score_rub"], markers=True,
            labels={"K_total": "Число сегментов K", "value": "Score на Q3 2025 (₽)"},
            title="Масштабирование: Score vs число сегментов K",
        )
        st.plotly_chart(fig_k, use_container_width=True)

    st.subheader("Важность признаков Uplift-модели (LightGBM Gain)")
    fig_imp = px.bar(
        imp.head(15).sort_values("importance_gain", ascending=True),
        x="importance_gain", y="feature", orientation="h",
        labels={"importance_gain": "Gain", "feature": "Признак"},
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.dataframe(comp_df, use_container_width=True, hide_index=True)
