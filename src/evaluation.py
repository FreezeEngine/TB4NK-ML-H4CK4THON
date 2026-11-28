"""
Statistical evaluation and Off-Policy Evaluation (DM, SNIPS, DR-OPE) on val_dataset (2025-07..09).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.clip(y_true, 0.0, None)
    mu = np.clip(y_pred, 1e-6, None)
    y_safe = np.maximum(y, 1e-9)
    term = np.where(y > 0, y * np.log(y_safe / mu) - (y - mu), mu)
    return float(2.0 * np.mean(term))


def evaluate_baseline_model(val_df: pd.DataFrame, mu0_val: np.ndarray) -> dict:
    ctrl = val_df["is_treated"].to_numpy() == 0
    y = val_df.loc[ctrl, "target_spend"].to_numpy(dtype=np.float64)
    p = mu0_val[ctrl]
    s24 = val_df.loc[ctrl, "s24_mean"].to_numpy(dtype=np.float64)
    shrunk = val_df.loc[ctrl, "hist_shrunk_baseline"].to_numpy(dtype=np.float64)
    return {
        "val_ctrl_n": int(ctrl.sum()),
        "mae_s24_raw": round(float(np.mean(np.abs(y - s24))), 2),
        "mae_shrunk_baseline": round(float(np.mean(np.abs(y - shrunk))), 2),
        "mae_lgbm_baseline": round(float(np.mean(np.abs(y - p))), 2),
        "wape_lgbm_baseline_pct": round(float(100.0 * np.sum(np.abs(y - p)) / np.sum(y)), 2),
        "calibration_ratio_pred_to_true": round(float(np.sum(p) / np.sum(y)), 4),
    }


def evaluate_uplift_model(val_df: pd.DataFrame, mu0_val: np.ndarray, u_pred_obs: np.ndarray) -> dict:
    """Evaluate uplift accuracy on observed treated rows of val_dataset."""
    tr = val_df["is_treated"].to_numpy() == 1
    y = val_df.loc[tr, "target_spend"].to_numpy(dtype=np.float64)
    mu0 = mu0_val[tr]
    u = u_pred_obs[tr]
    y_hat = mu0 * (1.0 + u)
    m_c = val_df.loc[tr, "m_c"].to_numpy(dtype=np.float64)
    r_pct = val_df.loc[tr, "rate_pct"].to_numpy(dtype=np.float64)
    cb_obs = val_df.loc[tr, "target_cashback"].to_numpy(dtype=np.float64)

    # Realized vs predicted net profit on logged offers
    realized_net = m_c * (y - mu0) - 0.7 * cb_obs
    pred_net = m_c * (mu0 * u) - 0.7 * (r_pct / 100.0) * y_hat

    # Calibration by rate bucket
    by_rate = {}
    for r in [1, 2, 3, 5, 7, 10]:
        rm = r_pct == r
        if rm.sum() > 0:
            obs_rel = float(y[rm].sum() / max(mu0[rm].sum(), 1e-9) - 1.0)
            pred_rel = float(y_hat[rm].sum() / max(mu0[rm].sum(), 1e-9) - 1.0)
            by_rate[str(r)] = {"n": int(rm.sum()), "obs_uplift_pct": round(obs_rel * 100, 1), "pred_uplift_pct": round(pred_rel * 100, 1)}

    # Policy-relevant ranking quality: top-20% predicted profitable offers' actual mean net score
    order = np.argsort(-pred_net)
    top20_n = max(1, int(0.20 * len(order)))
    top20_realized_mean = float(np.mean(realized_net[order[:top20_n]]))
    all_realized_mean = float(np.mean(realized_net))
    pos_pred_mask = pred_net > 0
    pos_pred_realized_mean = float(np.mean(realized_net[pos_pred_mask])) if pos_pred_mask.any() else 0.0

    return {
        "val_treated_n": int(tr.sum()),
        "treated_poisson_deviance": round(poisson_deviance(y, y_hat), 2),
        "treated_mae_rub": round(float(np.mean(np.abs(y - y_hat))), 2),
        "treated_wape_pct": round(float(100.0 * np.sum(np.abs(y - y_hat)) / np.sum(y)), 2),
        "treated_calibration_ratio": round(float(np.sum(y_hat) / np.sum(y)), 4),
        "all_logged_offers_mean_score_rub": round(all_realized_mean, 2),
        "top20pct_selected_mean_score_rub": round(top20_realized_mean, 2),
        "positive_pred_n": int(pos_pred_mask.sum()),
        "positive_pred_realized_mean_score_rub": round(pos_pred_realized_mean, 2),
        "by_rate": by_rate,
    }


def evaluate_policy_ope(
    val_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    mu0_val: np.ndarray,
    propensity_obs: np.ndarray,
    dm_uplift_fn,
    budget_s0_df: pd.DataFrame,
    n_bootstrap: int = 32,
    seed: int = 42,
) -> dict:
    """
    Off-Policy Evaluation of a quarterly policy `policy_df` (columns: user_id, category_id, rate_pct)
    on the 3-month validation quarter (2025-07..2025-09):
      - DM (Direct Method): model-predicted total quarterly Score
      - SNIPS (Self-Normalized IPS): model-free propensity-weighted realized Score on matched logged offers
      - DR-OPE (Doubly Robust OPE): DM + IPS residual correction (unbiased + lower variance)
      - Bootstrap 32-run CI on DR-OPE (mirrors competition 32-run evaluation)
    """
    pol = policy_df[["user_id", "category_id", "rate_pct"]].rename(columns={"rate_pct": "pi_rate"})
    v = val_df[["user_id", "month", "category_id", "rate_pct", "target_spend", "target_cashback", "m_c"]].copy()
    v["mu0"] = mu0_val
    v["prop_obs"] = np.clip(propensity_obs, 0.002, 1.0)
    v = v.merge(pol, on=["user_id", "category_id"], how="left")
    v["pi_rate"] = v["pi_rate"].fillna(0).astype(int)

    # Only rows where policy assigns an offer (pi_rate > 0) contribute incremental Score vs no-campaign baseline
    act_mask = v["pi_rate"].to_numpy() > 0
    if not act_mask.any():
        return {"n_offers": 0, "dm_score_rub": 0.0, "snips_score_rub": 0.0, "dr_score_rub": 0.0, "dr_se_rub": 0.0, "matched_logged": 0}

    va = v.loc[act_mask].reset_index(drop=True)
    va_full_idx = val_df.index[act_mask]
    pi_rates = va["pi_rate"].to_numpy()

    # Direct Method predicted net score per active (user, month, cat) row
    u_pi = dm_uplift_fn(val_df.loc[va_full_idx], pi_rates)
    mu0_a = va["mu0"].to_numpy()
    m_c_a = va["m_c"].to_numpy()
    r_frac = pi_rates / 100.0
    dm_row = m_c_a * (mu0_a * u_pi) - 0.7 * r_frac * mu0_a * (1.0 + u_pi)
    dm_total = float(np.sum(dm_row))

    # Realized net score on rows where logged action == policy action (matched rows)
    matched = (va["rate_pct"].to_numpy() == pi_rates)
    n_matched = int(matched.sum())
    realized_row = m_c_a * (va["target_spend"].to_numpy() - mu0_a) - 0.7 * va["target_cashback"].to_numpy()

    # Propensity weights (clipped at 99th pct to control variance in finite sample)
    w_raw = np.where(matched, 1.0 / va["prop_obs"].to_numpy(), 0.0)
    if n_matched > 0:
        w_cap = np.quantile(w_raw[matched], 0.98)
        w = np.minimum(w_raw, w_cap)
    else:
        w = w_raw

    # SNIPS: scales matched weighted mean to total active user-month-category rows
    snips_total = float(len(va) * np.sum(w * realized_row) / np.sum(w)) if np.sum(w) > 0 else 0.0

    # DR-OPE: DM + self-normalized IPS correction on residuals (realized - DM)
    resid = realized_row - dm_row
    dr_corr = float(len(va) * np.sum(w * resid) / np.sum(w)) if np.sum(w) > 0 else 0.0
    dr_total = dm_total + dr_corr

    # 32-run user-level cluster bootstrap for DR-OPE standard error
    rng = np.random.default_rng(seed)
    uids = va["user_id"].unique()
    u_dm = pd.Series(dm_row).groupby(va["user_id"]).sum()
    u_wr = pd.Series(w * resid).groupby(va["user_id"]).sum()
    u_w = pd.Series(w).groupby(va["user_id"]).sum()
    u_cnt = pd.Series(1.0, index=va.index).groupby(va["user_id"]).sum()

    boot_scores = []
    for _ in range(n_bootstrap):
        sample_u = rng.choice(uids, size=len(uids), replace=True)
        b_dm = float(u_dm.loc[sample_u].sum())
        b_w = float(u_w.loc[sample_u].sum())
        b_wr = float(u_wr.loc[sample_u].sum())
        b_n = float(u_cnt.loc[sample_u].sum())
        b_dr = b_dm + (b_n * b_wr / b_w if b_w > 0 else 0.0)
        boot_scores.append(b_dr)

    # Budget cost check on policy
    s0_map = budget_s0_df[["user_id", "category_id", "s0_2024"]]
    p_cost = policy_df.merge(s0_map, on=["user_id", "category_id"], how="left").fillna({"s0_2024": 0.0})
    budget_used = float((p_cost["rate_pct"] / 100.0 * 3.0 * p_cost["s0_2024"]).sum())

    return {
        "n_offers": int(len(policy_df)),
        "n_users_covered": int(policy_df["user_id"].nunique()),
        "budget_used_rub": round(budget_used, 2),
        "dm_score_rub": round(dm_total, 2),
        "snips_score_rub": round(snips_total, 2),
        "dr_score_rub": round(dr_total, 2),
        "dr_boot32_mean_rub": round(float(np.mean(boot_scores)), 2),
        "dr_boot32_std_rub": round(float(np.std(boot_scores)), 2),
        "matched_logged_rows": n_matched,
    }
