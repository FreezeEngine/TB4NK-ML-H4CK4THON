"""
End-to-end reproducible ML pipeline for the T-Bank x HSE Cashback Hackathon.

Architecture:
  1. Baseline Organic Spend Model (LightGBM Tweedie + shrunk-history blend + Cold-Start head)
  2. 4-Family Group-Bagged Stacking Ensemble for Cashback Uplift:
       - Level 1 (3-fold GroupKFold by user_id):
           * ParametricOffsetGLM (smooth Hill saturating curve)
           * OffsetLGBMUplift    (monotonic leaf-wise GBDT)
           * OffsetXGBUplift     (monotonic depth-wise GBDT)
           * OffsetCatBoostUplift (monotonic oblivious GBDT)
       - Level 2 (Meta-Stacker):
           * Simplex-constrained Poisson Deviance optimizer on Out-Of-Fold predictions
           * Cross-family + cross-fold epistemic uncertainty (SE)
  3. Two-Level Hybrid Segmentation:
       - Level 1: 8 interpretable banking behavioral + elasticity segments
       - Level 2: Profit-aligned sub-splits inside large macro segments (strictly distinct offers + real gain)
  4. Exact Budget-Constrained MILP Optimizer (budget <= 0.25% = 383,128.15 RUB, <= 3 categories)
  5. Exports `submission.csv` + complete CSV/Parquet/JSON dashboard data contract in `outputs/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from models import (
    BaselineSpendModel,
    BaggedStackingUplift,
    PropensityModel,
    select_model_features,
)
from evaluation import (
    evaluate_baseline_model,
    evaluate_uplift_model,
    evaluate_policy_ope,
)
from optimizer import (
    build_value_cost_tables,
    solve_segment_milp,
    solve_individual_lagrangian,
    build_naive_baseline_policy,
)
from segmentation import (
    build_behavioral_user_table,
    segment_behavioral_kmeans,
    segment_two_level_hybrid,
    segment_demographic_kmeans,
    name_behavioral_segments,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "final_data"
OUT_DIR = ROOT / "outputs"
SUB_PATH = ROOT / "submission.csv"

SEED = 42


def build_user_meta_snapshot(df_snapshot: pd.DataFrame) -> pd.DataFrame:
    """Extract one row per user from a single-month (user x category) snapshot."""
    cols = [
        "user_id", "is_salary_client", "segment_ord", "segment", "log_income",
        "income_rub_year_imp", "log_tot_spend_24", "tot_spend_24_all", "tot_spend_24_elig",
        "sow_24", "age_at_window_end", "tenure_years_2025", "credit_score", "num_cards",
        "has_deposit", "uses_app", "push_opt_in", "has_credit_card", "online_share_24",
        "cat_hhi_24", "is_moscow", "is_millionaire_city", "employment_type", "gender",
        "home_city", "is_cold_start_24", "hist_user_has_any_tx", "hist_user_is_inactive_last3",
        "hist_user_recency_months", "hist_user_spend_last3_mean",
    ]
    u = df_snapshot.drop_duplicates("user_id")[cols].copy()
    u = u.rename(columns={"hist_user_is_inactive_last3": "is_inactive_last3"})
    return u.sort_values("user_id").reset_index(drop=True)


class _SingleFamilyWrapper:
    def __init__(self, stacker: BaggedStackingUplift, family: str):
        self.stacker = stacker
        self.family = family

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        return self.stacker.predict_family(self.family, df, rate)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. LOADING FINAL_DATA ===")
    meta = json.loads((DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    train_df = pd.read_parquet(DATA_DIR / "train_dataset.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val_dataset.parquet")
    inf_df = pd.read_parquet(DATA_DIR / "inference_q4_dataset.parquet")
    cats_df = pd.read_parquet(DATA_DIR / "categories_clean.parquet")
    s0_df = pd.read_parquet(DATA_DIR / "budget_s0_2024.parquet")

    budget_025 = float(meta["budget"]["quarterly_budget_025_rub"])
    feat_cols, cat_cols = select_model_features(meta["columns"]["feature_cols"], meta["columns"]["cat_feature_cols"])
    print(f"Train={train_df.shape}, Val={val_df.shape}, Inf={inf_df.shape} | Budget(0.25%)={budget_025:,.2f} RUB")

    # =========================================================================
    # PHASE A: TEMPORAL VALIDATION (TRAIN 2025-01..06 -> VAL 2025-07..09)
    # =========================================================================
    print("\n=== 2. TRAINING BASELINE ORGANIC SPEND MODEL (VAL SPLIT) ===")
    base_val = BaselineSpendModel(seed=SEED).fit(train_df, feat_cols, cat_cols, val_df=val_df)
    mu0_tr = base_val.predict(train_df)
    mu0_va = base_val.predict(val_df)
    base_metrics = evaluate_baseline_model(val_df, mu0_va)
    print("Baseline Organic Metrics (VAL):", json.dumps(base_metrics, indent=2))

    print("\n=== 3. TRAINING 3-FOLD BAGGED + STACKED 4-FAMILY UPLIFT (GLM + LGBM + XGB + CATBOOST) ===")
    t1 = time.time()
    stack_val = BaggedStackingUplift(n_folds=3, seed=SEED).fit(train_df, mu0_tr, feat_cols, cat_cols)
    print(f"  BaggedStackingUplift fitted in {time.time() - t1:.1f}s")
    print("  Learned Level-2 Stacking Weights:", stack_val.meta_weights)
    print("  OOF Treated Poisson Deviance:", stack_val.oof_metrics)

    uplift_val_metrics = {}
    val_rates = val_df["rate_pct"].to_numpy()
    for fam in ["glm", "lgbm", "xgb", "catboost"]:
        u_obs = stack_val.predict_family(fam, val_df, val_rates)
        uplift_val_metrics[fam] = evaluate_uplift_model(val_df, mu0_va, u_obs)
    u_stack_obs = stack_val.predict_uplift(val_df, val_rates)
    uplift_val_metrics["stacked"] = evaluate_uplift_model(val_df, mu0_va, u_stack_obs)

    for name, m_res in uplift_val_metrics.items():
        print(
            f"  VAL [{name:8s}] Dev={m_res['treated_poisson_deviance']:7.1f} | "
            f"WAPE={m_res['treated_wape_pct']:5.1f}% | Cal={m_res['treated_calibration_ratio']:.3f} | "
            f"PosPred({m_res['positive_pred_n']:4d}) Realized={m_res['positive_pred_realized_mean_score_rub']:+6.1f} RUB"
        )

    prop_model = PropensityModel(seed=SEED).fit(train_df)
    prop_val_obs = prop_model.predict_propensity(val_df, val_rates)

    # =========================================================================
    # PHASE B: POLICY & SEGMENTATION COMPARISON ON VAL QUARTER (2025-07..09)
    # =========================================================================
    print("\n=== 4. VALIDATION POLICY COMPARISON (2025-07..09) ===")
    val_q3_start = val_df[val_df["month"] == "2025-07"].sort_values(["user_id", "category_id"]).reset_index(drop=True)
    mu0_q3_avg = (
        pd.DataFrame({"user_id": val_df["user_id"], "category_id": val_df["category_id"], "mu0": mu0_va})
        .groupby(["user_id", "category_id"])["mu0"]
        .mean()
        .reset_index()
    )
    val_q3_start = val_q3_start.merge(mu0_q3_avg, on=["user_id", "category_id"], how="left")
    mu0_val_dec = val_q3_start["mu0"].to_numpy()
    val_user_meta = build_user_meta_snapshot(val_q3_start)

    vc_val_stack = build_value_cost_tables(val_q3_start, mu0_val_dec, stack_val, horizon_months=3)
    val_u_table = build_behavioral_user_table(val_q3_start, val_user_meta, vc_val_stack)
    dm_eval_fn = stack_val.predict_uplift

    # Tune robust_alpha on VAL using two-level hybrid segmentation
    alpha_sweep = []
    best_alpha, best_dr = 0.75, -1e18
    for alpha in [0.0, 0.25, 0.50, 0.75, 1.0]:
        hyb_segs_a, _ = segment_two_level_hybrid(
            val_u_table, vc_val_stack, budget=budget_025, n_macro_active=6, robust_alpha=alpha, seed=SEED
        )
        _, pol_a, _ = solve_segment_milp(vc_val_stack, hyb_segs_a, budget=budget_025, robust_alpha=alpha)
        ope_a = evaluate_policy_ope(val_df, pol_a, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED)
        alpha_sweep.append({"robust_alpha": alpha, **ope_a})
        if ope_a["dr_score_rub"] > best_dr:
            best_dr, best_alpha = ope_a["dr_score_rub"], alpha
    print(f"  Best robust_alpha on VAL DR-OPE: {best_alpha} (DR-OPE={best_dr:+,.0f} RUB)")

    policy_comparisons = {}
    # 1. Naive rule-based baseline (top spend * m_c at 1%)
    pol_naive = build_naive_baseline_policy(s0_df, budget=budget_025, rate_pct=1)
    policy_comparisons["1_naive_top_spend_1pct"] = evaluate_policy_ope(
        val_df, pol_naive, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
    )
    # 2. Demographic K-Means (K=8) + MILP
    seg_demo = segment_demographic_kmeans(val_u_table, n_active_clusters=6, seed=SEED)
    _, pol_demo, _ = solve_segment_milp(vc_val_stack, seg_demo, budget=budget_025, robust_alpha=best_alpha)
    policy_comparisons["2_demo_kmeans_K8"] = evaluate_policy_ope(
        val_df, pol_demo, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
    )
    # 3. Single-family bagged models with Behavioral K=8 segmentation
    for fam in ["glm", "lgbm", "xgb", "catboost"]:
        vc_f = build_value_cost_tables(val_q3_start, mu0_val_dec, _SingleFamilyWrapper(stack_val, fam), horizon_months=3)
        u_f = build_behavioral_user_table(val_q3_start, val_user_meta, vc_f)
        s_f, _ = segment_behavioral_kmeans(u_f, n_active_clusters=6, seed=SEED)
        _, p_f, _ = solve_segment_milp(vc_f, s_f, budget=budget_025, robust_alpha=0.0)
        policy_comparisons[f"3_{fam}_bagged_K8"] = evaluate_policy_ope(
            val_df, p_f, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
        )
    # 4. Stacked Ensemble + Behavioral Macro K=8 + Robust MILP
    seg_behav_val, diag_behav_val = segment_behavioral_kmeans(val_u_table, n_active_clusters=6, seed=SEED)
    _, pol_behav_val, _ = solve_segment_milp(vc_val_stack, seg_behav_val, budget=budget_025, robust_alpha=best_alpha)
    policy_comparisons["4_stacked_behavioral_K8"] = evaluate_policy_ope(
        val_df, pol_behav_val, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
    )
    # 5. Stacked Ensemble + Two-Level Hybrid Segmentation (Behavioral Macro + Profit Sub-segments)
    seg_hyb_val, diag_hyb_val = segment_two_level_hybrid(
        val_u_table, vc_val_stack, budget=budget_025, n_macro_active=6, robust_alpha=best_alpha, seed=SEED
    )
    _, pol_hyb_val, _ = solve_segment_milp(vc_val_stack, seg_hyb_val, budget=budget_025, robust_alpha=best_alpha)
    policy_comparisons["5_stacked_hybrid_2level"] = evaluate_policy_ope(
        val_df, pol_hyb_val, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
    )
    # 6. Policy Tree Distilled (O(N) scalable rules)
    _, pol_tree_val, _ = solve_segment_milp(vc_val_stack, diag_hyb_val["hybrid_tree_segs"], budget=budget_025, robust_alpha=best_alpha)
    ope_tree = evaluate_policy_ope(val_df, pol_tree_val, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED)
    ope_tree["tree_fidelity"] = diag_hyb_val["hybrid_tree_fidelity_depth5"]
    policy_comparisons["6_policy_tree_scalable"] = ope_tree
    # 7. Individual Theoretical Upper Bound
    pol_indiv_val, _ = solve_individual_lagrangian(vc_val_stack, budget=budget_025, robust_alpha=best_alpha)
    policy_comparisons["7_individual_upper_bound"] = evaluate_policy_ope(
        val_df, pol_indiv_val, mu0_va, prop_val_obs, dm_eval_fn, s0_df, seed=SEED
    )

    print("\n=== VAL POLICY COMPARISON SUMMARY (2025-07..09) ===")
    for k, v in policy_comparisons.items():
        print(
            f"  {k:28s} | Bud={v['budget_used_rub']:9,.0f} | "
            f"DM={v['dm_score_rub']:+9,.0f} | SNIPS={v['snips_score_rub']:+9,.0f} | "
            f"DR-OPE={v['dr_score_rub']:+9,.0f} +/- {v['dr_boot32_std_rub']:7,.0f}"
        )

    # =========================================================================
    # PHASE C: FINAL RETRAINING ON FULL 2025 (2025-01..09, 13,658 OFFERS) -> Q4
    # =========================================================================
    print("\n=== 5. RETRAINING FINAL BAGGED + STACKED MODELS ON FULL 2025 (13,658 OFFERS) ===")
    full_25 = pd.concat([train_df, val_df], ignore_index=True)

    base_full = BaselineSpendModel(seed=SEED)
    base_full.blend_w = base_val.blend_w
    base_full.cal_scale = base_val.cal_scale
    base_full.fit(full_25, feat_cols, cat_cols, val_df=None)
    mu0_full_25 = base_full.predict(full_25)
    mu0_q4 = base_full.predict(inf_df)

    t1 = time.time()
    stack_full = BaggedStackingUplift(n_folds=3, seed=SEED).fit(full_25, mu0_full_25, feat_cols, cat_cols)
    print(f"  Final BaggedStackingUplift fitted in {time.time() - t1:.1f}s")
    print("  Final Level-2 Stacking Weights:", stack_full.meta_weights)
    print("  Final Full-2025 OOF Deviance:", stack_full.oof_metrics)

    print("\n=== 6. Q4 2025 TWO-LEVEL HYBRID SEGMENTATION & EXACT MILP ===")
    vc_q4 = build_value_cost_tables(inf_df, mu0_q4, stack_full, horizon_months=3, s0_col="s24_mean")
    q4_user_meta = build_user_meta_snapshot(inf_df)
    q4_u_table = build_behavioral_user_table(inf_df, q4_user_meta, vc_q4)

    # K-sweep justification on Level-1 behavioral segments
    k_just = []
    for k_act in [4, 5, 6, 7, 8, 9, 10]:
        useg_k, diag_k = segment_behavioral_kmeans(q4_u_table, n_active_clusters=k_act, seed=SEED)
        off_k, _, info_k = solve_segment_milp(vc_q4, useg_k, budget=budget_025, robust_alpha=best_alpha)
        bundles = [
            tuple((int(r.category_id), int(r.rate_pct)) for r in off_k[off_k["segment_id"] == g].sort_values("category_id").itertuples())
            for g in range(2, 2 + k_act)
        ]
        k_just.append({
            "K_total": k_act + 2, "K_active": k_act,
            "silhouette": diag_k["silhouette_score"],
            "davies_bouldin": diag_k["davies_bouldin_index"],
            "tree_fidelity": diag_k["tree_fidelity_depth4"],
            "unique_active_bundles": len(set(bundles)),
            "expected_score_rub": info_k["expected_score_rub"],
            "budget_util_pct": info_k["budget_util_pct"],
        })

    # Run Two-Level Hybrid Segmentation (Macro Behavioral K=8 + Profit Sub-segments)
    q4_user_segs, q4_diag = segment_two_level_hybrid(
        q4_u_table, vc_q4, budget=budget_025, n_macro_active=6, robust_alpha=best_alpha, seed=SEED
    )
    q4_seg_offers, q4_sub_df, q4_milp_info = solve_segment_milp(
        vc_q4, q4_user_segs, budget=budget_025, robust_alpha=best_alpha
    )
    # Also score pure Macro K=8, Tree Distilled, and Individual Upper Bound
    _, _, q4_macro_info = solve_segment_milp(vc_q4, q4_diag["macro_segs"], budget=budget_025, robust_alpha=best_alpha)
    _, _, q4_tree_info = solve_segment_milp(vc_q4, q4_diag["hybrid_tree_segs"], budget=budget_025, robust_alpha=best_alpha)
    _, q4_indiv_info = solve_individual_lagrangian(vc_q4, budget=budget_025, robust_alpha=best_alpha)

    seg_summary_df = name_behavioral_segments(q4_u_table, q4_user_segs, q4_seg_offers, cats_df)

    # --- EXPORT SUBMISSION & COMPLETE DASHBOARD DATA CONTRACT ---
    q4_sub_df.to_csv(SUB_PATH, sep=";", index=False)

    q4_user_segs_full = (
        q4_user_segs
        .merge(seg_summary_df[["segment_id", "segment_name"]], on="segment_id", how="left")
        .merge(q4_u_table, on="user_id", how="left")
    )
    q4_user_segs_full.to_parquet(OUT_DIR / "user_segments.parquet", index=False)
    q4_user_segs_full.to_csv(OUT_DIR / "user_segments.csv", sep=";", index=False)

    q4_seg_offers_named = (
        q4_seg_offers
        .merge(seg_summary_df[["segment_id", "segment_name"]], on="segment_id", how="left")
        .merge(cats_df[["category_id", "slug", "name", "m_c", "r_max_pct"]], on="category_id", how="left")
    )
    q4_seg_offers_named.to_csv(OUT_DIR / "segment_offers.csv", sep=";", index=False)
    seg_summary_df.to_csv(OUT_DIR / "segment_summary.csv", sep=";", index=False)
    vc_q4.to_parquet(OUT_DIR / "q4_value_cost.parquet", index=False)

    # Compact aggregated CSV for dashboard rate-curve charts (segment x category x rate)
    scr = (
        vc_q4.merge(q4_user_segs[["user_id", "segment_id"]], on="user_id", how="inner")
        .groupby(["segment_id", "category_id", "rate_pct"], as_index=False)
        .agg(
            n_users=("user_id", "count"),
            mean_uplift_pct=("u_mean", lambda s: round(100.0 * float(s.mean()), 2)),
            total_mu0_3m_rub=("mu0_monthly", lambda s: round(3.0 * float(s.sum()), 2)),
            total_delta_spend_rub=("delta_spend", lambda s: round(float(s.sum()), 2)),
            total_expected_cb_rub=("expected_cb", lambda s: round(float(s.sum()), 2)),
            total_budget_cost_rub=("C_bud", lambda s: round(float(s.sum()), 2)),
            total_expected_score_rub=("V_mean", lambda s: round(float(s.sum()), 2)),
            total_score_se_rub=("V_se", lambda s: round(float(s.sum()), 2)),
        )
        .merge(seg_summary_df[["segment_id", "segment_name"]], on="segment_id", how="left")
        .merge(cats_df[["category_id", "slug", "name", "m_c", "r_max_pct"]], on="category_id", how="left")
    )
    scr.to_csv(OUT_DIR / "segment_category_rates.csv", sep=";", index=False)

    (OUT_DIR / "policy_tree_rules.txt").write_text(q4_diag["hybrid_tree_rules_text"], encoding="utf-8")

    # Average LightGBM gain importance across bagged folds
    lgb_imps = np.mean(
        [m.model.booster_.feature_importance(importance_type="gain") for m in stack_full.fold_models["lgbm"]],
        axis=0,
    )
    imp_df = pd.DataFrame({
        "feature": stack_full.fold_models["lgbm"][0].feat_cols,
        "importance_gain": lgb_imps,
    }).sort_values("importance_gain", ascending=False).head(25)
    imp_df.to_csv(OUT_DIR / "uplift_feature_importance.csv", index=False)

    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "baseline_val_metrics": base_metrics,
        "stacking_val_weights": stack_val.meta_weights,
        "stacking_val_oof_deviance": stack_val.oof_metrics,
        "stacking_full_weights": stack_full.meta_weights,
        "stacking_full_oof_deviance": stack_full.oof_metrics,
        "uplift_val_metrics": uplift_val_metrics,
        "policy_val_comparison": policy_comparisons,
        "val_alpha_sweep": alpha_sweep,
        "segmentation_justification_k_sweep": k_just,
        "selected_hyperparams": {
            "n_macro_segments": 8,
            "n_final_hybrid_segments": q4_diag["n_hybrid_segments"],
            "hybrid_splits": q4_diag["hybrid_splits"],
            "robust_alpha": best_alpha,
            "n_bagging_folds": 3,
            "stacking_families": ["glm", "lgbm", "xgb", "catboost"],
        },
        "segmentation_quality": {
            "macro_silhouette": q4_diag["silhouette_score"],
            "macro_davies_bouldin": q4_diag["davies_bouldin_index"],
            "macro_tree_fidelity_depth4": q4_diag["tree_fidelity_depth4"],
            "hybrid_tree_fidelity_depth5": q4_diag["hybrid_tree_fidelity_depth5"],
        },
        "q4_macro_K8_milp": q4_macro_info,
        "q4_final_segment_milp": q4_milp_info,
        "q4_policy_tree_distilled": {"tree_fidelity": q4_diag["hybrid_tree_fidelity_depth5"], **q4_tree_info},
        "q4_individual_upper_bound": q4_indiv_info,
        "segment_efficiency_vs_individual_pct": round(
            100.0 * q4_milp_info["expected_score_rub"] / max(q4_indiv_info["expected_score_rub"], 1.0), 1
        ),
    }
    (OUT_DIR / "metrics_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Q4 2025 FINAL TWO-LEVEL HYBRID SEGMENTS ===")
    print(
        seg_summary_df[
            ["segment_id", "segment_name", "n_users", "mean_age", "median_income_k", "salary_share_pct", "mean_elast_2pct", "expected_score_rub", "budget_used_rub", "assigned_offers"]
        ].to_string(index=False)
    )
    print("\n=== FINAL Q4 TOTALS ===")
    print(f"  Macro Behavioral (K=8):   Score={q4_macro_info['expected_score_rub']:+10,.2f} RUB | Budget={q4_macro_info['budget_util_pct']}%")
    print(f"  Hybrid 2-Level (K={q4_diag['n_hybrid_segments']:2d}):   Score={q4_milp_info['expected_score_rub']:+10,.2f} RUB | Budget={q4_milp_info['budget_used_rub']:10,.2f} RUB ({q4_milp_info['budget_util_pct']}%) | Offers={q4_milp_info['n_client_offers']} | Clients={q4_milp_info['n_clients_covered']}")
    print(f"  Policy Tree (O(N) rules): Score={q4_tree_info['expected_score_rub']:+10,.2f} RUB | Fidelity={q4_diag['hybrid_tree_fidelity_depth5']:.3f}")
    print(f"  Individual Upper Bound:   Score={q4_indiv_info['expected_score_rub']:+10,.2f} RUB (Hybrid captures {report['segment_efficiency_vs_individual_pct']}% of theoretical optimum!)")
    print(f"  Total runtime: {report['runtime_sec']}s")


if __name__ == "__main__":
    main()
