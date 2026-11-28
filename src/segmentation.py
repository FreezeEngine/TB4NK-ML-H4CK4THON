"""
Interpretable banking customer segmentation for cashback policy assignment:
  1. Behavioral + Elasticity K-Means (PRIMARY):
       - Operates on 13 transparent financial, loyalty, and lifestyle spend-share features
         plus ML-predicted elasticity index.
       - Explicitly separates 2 operational groups:
           * S0: Inactive / Churned (0 tx in last 3 months) -> 0 offers (saves budget)
           * S1: New / Cold-Start (s0_2024 == 0, incl. user_id=199) -> 0 RUB budget cost
       - Produces distinct, business-readable client archetypes with unique offer bundles,
         validated by Silhouette, Davies-Bouldin, Tree Fidelity, and downstream Score.
  2. Demographic K-Means (baseline comparison).
  3. Policy Tree Distillation (explicit business rules for O(N) scaling to 50M+ clients).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


BEHAVIORAL_SEG_COLS = [
    "is_salary_client", "log_income", "log_tot_spend_24", "age_at_window_end",
    "pred_elast_2pct", "online_share_24",
    "sh_travel", "sh_dining", "sh_fashion_beauty", "sh_digital_ent_hobby",
    "sh_auto_taxi", "sh_home_health", "sh_groceries",
]

# Balanced weights: loyalty/elasticity drivers + lifestyle spend shares
BEHAVIORAL_SEG_WEIGHTS = np.array(
    [1.5, 1.2, 1.2, 0.8, 1.8, 0.7, 1.6, 1.4, 1.4, 1.4, 1.0, 1.0, 1.0],
    dtype=np.float64,
)

DEMO_COLS = [
    "is_salary_client", "segment_ord", "log_income", "log_tot_spend_24",
    "sow_24", "age_at_window_end", "tenure_years_2025", "credit_score",
    "num_cards", "has_deposit", "uses_app", "online_share_24",
]


def build_behavioral_user_table(
    snapshot_df: pd.DataFrame,
    user_meta: pd.DataFrame,
    vc_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build clean 1-row-per-user table with 7 lifestyle spend shares + financial/loyalty profile
    + ML-predicted elasticity index at 2% cashback.
    """
    piv = snapshot_df.pivot(index="user_id", columns="category_id", values="cat_share_24").fillna(0.0)
    u = user_meta.sort_values("user_id").reset_index(drop=True).copy()

    def _sum_cats(cids: list[int]) -> np.ndarray:
        cols = [c for c in cids if c in piv.columns]
        s = piv[cols].sum(axis=1)
        return u["user_id"].map(s).fillna(0.0).to_numpy(dtype=np.float64)

    u["sh_travel"] = _sum_cats([22])
    u["sh_dining"] = _sum_cats([5, 6])
    u["sh_fashion_beauty"] = _sum_cats([17, 18])
    u["sh_digital_ent_hobby"] = _sum_cats([14, 20, 21])
    u["sh_auto_taxi"] = _sum_cats([4, 8, 9, 11])
    u["sh_home_health"] = _sum_cats([15, 19, 7])
    u["sh_groceries"] = _sum_cats([1, 2, 3])

    u_elast = vc_df[vc_df["rate_pct"] == 2].groupby("user_id")["u_mean"].mean().rename("pred_elast_2pct")
    u = u.merge(u_elast, on="user_id", how="left").fillna({"pred_elast_2pct": 0.5})
    return u


def _special_masks(u_table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inactive = u_table["is_inactive_last3"].to_numpy() == 1
    cold24 = (u_table["is_cold_start_24"].to_numpy() == 1) & (~inactive)
    active = (~inactive) & (~cold24)
    return inactive, cold24, active


def segment_behavioral_kmeans(
    u_table: pd.DataFrame,
    n_active_clusters: int = 6,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Primary interpretable banking segmentation:
      - Segment 0: Inactive / Churned
      - Segment 1: New / Cold-Start (s0_2024 == 0)
      - Segments 2..(n_active_clusters+1): K-Means on transparent behavioral + elasticity features
    Returns user_segments DataFrame and cluster quality metrics (Silhouette, DBI, Tree Fidelity).
    """
    inactive, cold24, active = _special_masks(u_table)
    X_raw = u_table.loc[active, BEHAVIORAL_SEG_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    X_std = StandardScaler().fit_transform(X_raw) * BEHAVIORAL_SEG_WEIGHTS

    km = KMeans(n_clusters=n_active_clusters, n_init=30, random_state=seed)
    labels_act = km.fit_predict(X_std) + 2

    sil = float(silhouette_score(X_std, labels_act))
    dbi = float(davies_bouldin_score(X_std, labels_act))

    # Measure interpretability via depth-4 DecisionTree on raw human-readable features
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=seed)
    dt.fit(X_raw, labels_act)
    tree_fid = float(np.mean(dt.predict(X_raw) == labels_act))
    rules_txt = export_text(dt, feature_names=BEHAVIORAL_SEG_COLS, max_depth=4)

    seg_ids = np.zeros(len(u_table), dtype=np.int32)
    seg_ids[inactive] = 0
    seg_ids[cold24] = 1
    seg_ids[active] = labels_act.astype(np.int32)

    user_segs = pd.DataFrame({
        "user_id": u_table["user_id"].to_numpy(dtype=np.int32),
        "segment_id": seg_ids,
    })

    # Also produce tree-distilled segment assignment for O(N) rule-based scaling benchmark
    tree_ids = seg_ids.copy()
    tree_ids[active] = dt.predict(X_raw).astype(np.int32)
    tree_segs = pd.DataFrame({
        "user_id": u_table["user_id"].to_numpy(dtype=np.int32),
        "segment_id": tree_ids,
    })

    diag = {
        "n_total_segments": int(n_active_clusters + 2),
        "n_active_segments": int(n_active_clusters),
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(dbi, 3),
        "tree_fidelity_depth4": round(tree_fid, 4),
        "tree_rules_text": rules_txt,
        "tree_user_segs": tree_segs,
    }
    return user_segs, diag


def segment_demographic_kmeans(
    u_table: pd.DataFrame,
    n_active_clusters: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Baseline segmentation: standard demographic/RFM K-Means without lifestyle or elasticity."""
    inactive, cold24, active = _special_masks(u_table)
    cols = [c for c in DEMO_COLS if c in u_table.columns]
    X_act = StandardScaler().fit_transform(u_table.loc[active, cols].fillna(0.0).to_numpy())
    km = KMeans(n_clusters=n_active_clusters, n_init=25, random_state=seed)
    labels_act = km.fit_predict(X_act) + 2

    seg_ids = np.zeros(len(u_table), dtype=np.int32)
    seg_ids[inactive] = 0
    seg_ids[cold24] = 1
    seg_ids[active] = labels_act.astype(np.int32)
    return pd.DataFrame({
        "user_id": u_table["user_id"].to_numpy(dtype=np.int32),
        "segment_id": seg_ids,
    })


from optimizer import solve_segment_milp


def segment_two_level_hybrid(
    u_table: pd.DataFrame,
    vc_df: pd.DataFrame,
    budget: float,
    n_macro_active: int = 6,
    min_macro_to_split: int = 180,
    min_sub_size: int = 50,
    min_gain_rub: float = 1200.0,
    robust_alpha: float = 0.75,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Two-Level Hybrid Segmentation combining BOTH worlds:
      - Level 1 (Macro): 100% interpretable behavioral + elasticity K-Means (6 active + Cold-Start + Inactive).
      - Level 2 (Micro): Profit-aligned sub-clustering INSIDE large macro segments, accepted ONLY if:
          (a) both sub-segments have >= min_sub_size clients,
          (b) the split produces strictly distinct offer bundles (no duplicate offers!), and
          (c) the split increases robust MILP objective by >= min_gain_rub.
    """
    macro_segs, diag = segment_behavioral_kmeans(u_table, n_active_clusters=n_macro_active, seed=seed)
    base_offers, _, base_info = solve_segment_milp(vc_df, macro_segs, budget=budget, robust_alpha=robust_alpha)

    # Precompute signed-log profit vector per user across categories for sub-splitting
    tmp = vc_df.copy()
    tmp["V_obj"] = tmp["V_mean"] - robust_alpha * tmp["V_se"]
    best_v = tmp.sort_values("V_obj", ascending=False).drop_duplicates(["user_id", "category_id"])
    piv_v = best_v.pivot(index="user_id", columns="category_id", values="V_obj").fillna(0.0)
    signed_log_v = pd.DataFrame(
        np.sign(piv_v.to_numpy()) * np.log1p(np.abs(piv_v.to_numpy())),
        index=piv_v.index,
        columns=piv_v.columns,
    )

    cur_segs = macro_segs.copy()
    cur_segs["macro_segment_id"] = cur_segs["segment_id"].copy()
    cur_obj = base_info["robust_obj_rub"]
    next_id = int(cur_segs["segment_id"].max()) + 1
    splits_done = []

    # Try splitting largest active macro segments first
    macro_sizes = (
        cur_segs[cur_segs["segment_id"] >= 2]
        .groupby("segment_id")
        .size()
        .sort_values(ascending=False)
    )
    for mid, sz in macro_sizes.items():
        if sz < min_macro_to_split:
            continue
        uids = cur_segs.loc[cur_segs["segment_id"] == mid, "user_id"].to_numpy()
        X_sub = signed_log_v.reindex(uids).fillna(0.0).to_numpy()
        el_sub = u_table.set_index("user_id").reindex(uids)["pred_elast_2pct"].fillna(0.5).to_numpy()[:, None]
        X_comb = StandardScaler().fit_transform(np.hstack([X_sub, el_sub * 2.0]))

        km2 = KMeans(n_clusters=2, n_init=20, random_state=seed)
        sub_lbl = km2.fit_predict(X_comb)
        c0, c1 = int((sub_lbl == 0).sum()), int((sub_lbl == 1).sum())
        if min(c0, c1) < min_sub_size:
            continue

        cand_segs = cur_segs.copy()
        sub1_uids = uids[sub_lbl == 1]
        cand_segs.loc[cand_segs["user_id"].isin(sub1_uids), "segment_id"] = next_id
        cand_off, _, cand_info = solve_segment_milp(vc_df, cand_segs, budget=budget, robust_alpha=robust_alpha)

        b0 = tuple((int(r.category_id), int(r.rate_pct)) for r in cand_off[cand_off["segment_id"] == mid].sort_values("category_id").itertuples())
        b1 = tuple((int(r.category_id), int(r.rate_pct)) for r in cand_off[cand_off["segment_id"] == next_id].sort_values("category_id").itertuples())
        gain = cand_info["robust_obj_rub"] - cur_obj

        if b0 != b1 and gain >= min_gain_rub:
            cur_segs = cand_segs
            cur_obj = cand_info["robust_obj_rub"]
            splits_done.append({"macro_id": int(mid), "new_sub_id": int(next_id), "sizes": [c0, c1], "robust_gain_rub": round(gain, 1)})
            next_id += 1

    # Fit interpretable depth-5 Decision Tree on ALL hybrid segments for O(N) scaling check
    act = cur_segs["segment_id"].to_numpy() >= 2
    u_aligned = cur_segs[["user_id"]].merge(u_table, on="user_id", how="left")
    X_raw_act = u_aligned.loc[act, BEHAVIORAL_SEG_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    y_act = cur_segs.loc[act, "segment_id"].to_numpy()
    dt_hyb = DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=seed).fit(X_raw_act, y_act)
    hyb_tree_fid = float(np.mean(dt_hyb.predict(X_raw_act) == y_act))
    hyb_tree_ids = cur_segs["segment_id"].to_numpy().copy()
    hyb_tree_ids[act] = dt_hyb.predict(X_raw_act).astype(np.int32)
    hyb_tree_segs = pd.DataFrame({"user_id": cur_segs["user_id"].to_numpy(dtype=np.int32), "segment_id": hyb_tree_ids})

    diag_hyb = {
        **diag,
        "n_hybrid_segments": int(cur_segs["segment_id"].nunique()),
        "hybrid_splits": splits_done,
        "hybrid_tree_fidelity_depth5": round(hyb_tree_fid, 4),
        "hybrid_tree_rules_text": export_text(dt_hyb, feature_names=BEHAVIORAL_SEG_COLS, max_depth=4),
        "hybrid_tree_segs": hyb_tree_segs,
        "macro_segs": macro_segs,
    }
    return cur_segs, diag_hyb


def name_behavioral_segments(
    u_table: pd.DataFrame,
    user_segs: pd.DataFrame,
    seg_offers: pd.DataFrame,
    cats_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Assign crisp, human-readable banking archetype names and full KPI summary to every segment.
    """
    cat_names = cats_df.set_index("category_id")["name"].to_dict()
    m = user_segs.merge(u_table, on="user_id", how="left")

    rows = []
    for sid, grp in m.groupby("segment_id"):
        g_off = seg_offers[seg_offers["segment_id"] == sid].sort_values("V_mean", ascending=False)
        offers_str = ", ".join(
            f"{cat_names.get(int(r.category_id), r.category_id)} ({int(r.rate_pct)}%)"
            for r in g_off.itertuples()
        ) if len(g_off) > 0 else "Без кэшбэка"

        sal = float(grp["is_salary_client"].mean())
        inc_k = float(grp["income_rub_year_imp"].median() / 1e3)
        age = float(grp["age_at_window_end"].mean())
        auto_sh = float(grp["sh_auto_taxi"].mean())
        din_sh = float(grp["sh_dining"].mean())
        trav_sh = float(grp["sh_travel"].mean())
        elast = float(grp["pred_elast_2pct"].mean())

        if sid == 0:
            name = "S0: Неактивные / Отток"
            desc = "0 транзакций в июле–сентябре 2025; кэшбэк не назначаем (экономия бюджета)."
        elif sid == 1:
            name = "S1: Новые клиенты (Cold-Start)"
            desc = "Нет трат в 2024 (s0=0, вкл. user_id=199); нулевая цена в бюджете, высокая эластичность."
        elif len(g_off) == 0:
            name = f"S{sid}: Неэластичные зарплатные (Без кэшбэка)"
            desc = f"Зарплатные {sal*100:.0f}%, доход {inc_k:.0f}k ₽, низкая реакция ({elast*100:.0f}%) — тратят и так, кэшбэк убыточен."
        elif auto_sh >= 0.35:
            name = f"S{sid}: Автомобилисты (авто {auto_sh*100:.0f}%)"
            desc = "Половина расходов на авто/АЗС/дороги; стимулируем высокомаржинальные категории (АЗС убыточны при m_c=1.2%)."
        elif din_sh >= 0.25:
            name = f"S{sid}: Гурманы (кафе/рестораны {din_sh*100:.0f}%)"
            desc = "Треть трат в ресторанах/фастфуде (тратят там и так); кэшбэк даём в смежные высокомаржинальные категории."
        elif sal >= 0.70 and inc_k >= 1000:
            name = f"S{sid}: Состоятельные зарплатные (Affluent/Premium)"
            desc = "Высокий доход, зарплатные клиенты с умеренной реакцией — убираем дорогие Путешествия, оставляем точечный кэшбэк."
        elif sal >= 0.70:
            name = f"S{sid}: Зарплатный Mass (ядро банка)"
            desc = "Зарплатные mass-клиенты с умеренной эластичностью; аккуратные ставки 1–2%."
        elif age >= 58:
            name = f"S{sid}: Старшее поколение (незарплатные)"
            desc = "Возраст 60+, не-зарплатные, высокая доля путешествий и хорошая реакция на кэшбэк."
        elif sal <= 0.30 and elast >= 1.15:
            name = f"S{sid}: Незарплатные с макс. реакцией (топ-драйвер)"
            desc = "Незарплатные клиенты с максимальным потенциалом перетока трат из других банков."
        elif sal <= 0.30:
            name = f"S{sid}: Активные незарплатные (лайфстайл)"
            desc = "Незарплатные клиенты с высокой реакцией на кэшбэк и выраженными тратами на досуг/путешествия."
        else:
            name = f"S{sid}: Сбалансированные активные"
            desc = "Смешанный профиль трат со средней эластичностью."

        rows.append({
            "segment_id": int(sid),
            "segment_name": name,
            "segment_description": desc,
            "n_users": int(len(grp)),
            "share_users_pct": round(100.0 * len(grp) / len(m), 1),
            "mean_age": round(age, 1),
            "median_income_k": round(inc_k, 1),
            "mean_spend24_mo_k": round(float(grp["tot_spend_24_elig"].mean() / 12e3), 1),
            "salary_share_pct": round(100.0 * sal, 1),
            "mass_share_pct": round(100.0 * float((grp["segment"] == "mass").mean()), 1),
            "mean_elast_2pct": round(100.0 * elast, 1),
            "sh_travel_pct": round(100.0 * trav_sh, 1),
            "sh_dining_pct": round(100.0 * din_sh, 1),
            "sh_auto_pct": round(100.0 * auto_sh, 1),
            "sh_fashion_pct": round(100.0 * float(grp["sh_fashion_beauty"].mean()), 1),
            "sh_digital_pct": round(100.0 * float(grp["sh_digital_ent_hobby"].mean()), 1),
            "n_offers_assigned": int(len(g_off)),
            "assigned_offers": offers_str,
            "expected_score_rub": round(float(g_off["V_mean"].sum()), 2),
            "expected_delta_spend_rub": round(float(g_off["delta_spend"].sum()), 2),
            "expected_cashback_rub": round(float(g_off["expected_cb"].sum()), 2),
            "budget_used_rub": round(float(g_off["C_bud"].sum()), 2),
        })
    return pd.DataFrame(rows).sort_values("expected_score_rub", ascending=False).reset_index(drop=True)
