"""
Exact combinatorial portfolio optimization (MILP via scipy.optimize.milp / HiGHS)
for both:
  1. Segment-level cashback assignment (strict docx / offer_rules.json compliance)
  2. Individual-level assignment (theoretical upper-bound benchmark)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

RATE_GRID = [1, 2, 3, 5, 7, 10]


def build_value_cost_tables(
    base_df: pd.DataFrame,
    mu0: np.ndarray,
    uplift_fn,
    horizon_months: int = 3,
    lambda_client: float = 0.3,
    s0_col: str = "s24_mean",
) -> pd.DataFrame:
    """
    Evaluate every valid (user_id, category_id, rate_pct) triple:
      - V_mean : expected net Score over horizon_months
      - V_se   : cross-model uncertainty (std of expected Score) for robust optimization
      - C_bud  : exact deterministic budget cost matching check_submission.py
      - delta_spend, expected_cb : business metrics for reporting & dashboard
    """
    cb_weight = 1.0 - lambda_client  # 0.7
    rows = []
    for r in RATE_GRID:
        elig_mask = base_df["r_max_pct"].to_numpy() >= r
        sub = base_df.loc[elig_mask].reset_index(drop=True)
        mu0_sub = mu0[elig_mask]
        r_arr = np.full(len(sub), r, dtype=np.float64)

        if hasattr(uplift_fn, "predict_uplift_with_se"):
            u_mean, u_se = uplift_fn.predict_uplift_with_se(sub, r_arr)
        else:
            u_mean = uplift_fn.predict_uplift(sub, r_arr)
            u_se = np.zeros_like(u_mean)

        m_c = sub["m_c"].to_numpy(dtype=np.float64)
        s0 = sub[s0_col].to_numpy(dtype=np.float64)
        r_frac = r / 100.0

        delta_s = horizon_months * mu0_sub * u_mean
        exp_cb = horizon_months * r_frac * mu0_sub * (1.0 + u_mean)
        v_mean = m_c * delta_s - cb_weight * exp_cb

        # Uncertainty propagation from u_se: dV/du = horizon * mu0 * (m_c - cb_weight * r_frac)
        dv_du = np.abs(horizon_months * mu0_sub * (m_c - cb_weight * r_frac))
        v_se = dv_du * u_se

        c_bud = horizon_months * r_frac * s0

        part = pd.DataFrame({
            "user_id": sub["user_id"].to_numpy(dtype=np.int32),
            "category_id": sub["category_id"].to_numpy(dtype=np.int16),
            "rate_pct": np.int8(r),
            "mu0_monthly": mu0_sub,
            "s0_2024": s0,
            "u_mean": u_mean,
            "u_se": u_se,
            "delta_spend": delta_s,
            "expected_cb": exp_cb,
            "V_mean": v_mean,
            "V_se": v_se,
            "C_bud": c_bud,
        })
        rows.append(part)

    return pd.concat(rows, ignore_index=True)


def solve_segment_milp(
    vc_df: pd.DataFrame,
    user_segments: pd.DataFrame,
    budget: float,
    max_cats: int = 3,
    robust_alpha: float = 0.0,
    budget_safety: float = 0.9999,
    exclude_segments: set[int] | None = None,
    min_segment_offer_val: float = 25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Solve exact 0-1 MILP for segment-level offers:
      max  sum_{g,c,r} (V_{g,c,r} - robust_alpha * SE_{g,c,r}) * z_{g,c,r}
      s.t. sum_r z_{g,c,r} <= 1            for all (g, c)
           sum_{c,r} z_{g,c,r} <= max_cats for all g
           sum_{g,c,r} C_{g,c,r} * z_{g,c,r} <= budget * budget_safety
           z_{g,c,r} in {0, 1}

    Returns:
      - seg_offers_df: selected (segment_id, category_id, rate_pct, ...)
      - sub_df       : expanded client-level (user_id, category_id, rate_pct)
      - info         : solver status, expected score, budget used, shadow price proxy
    """
    m = vc_df.merge(user_segments[["user_id", "segment_id"]], on="user_id", how="inner")
    # Aggregate across users in each segment (variance adds as sum of squares under independence,
    # or conservatively as L1 sum of SEs for correlated model error — we use conservative L1 * 0.5 + L2 * 0.5)
    m["V_se_sq"] = m["V_se"] ** 2
    agg = m.groupby(["segment_id", "category_id", "rate_pct"], as_index=False).agg(
        V_mean=("V_mean", "sum"),
        V_se_l1=("V_se", "sum"),
        V_se_sq=("V_se_sq", "sum"),
        C_bud=("C_bud", "sum"),
        delta_spend=("delta_spend", "sum"),
        expected_cb=("expected_cb", "sum"),
        n_users=("user_id", "count"),
    )
    agg["V_se_agg"] = 0.5 * agg["V_se_l1"] + 0.5 * np.sqrt(agg["V_se_sq"])
    agg["V_obj"] = agg["V_mean"] - robust_alpha * agg["V_se_agg"]

    # Prune non-profitable / tiny-noise candidates and explicitly excluded segments (e.g. Segment 0 = Churned)
    if exclude_segments is None:
        exclude_segments = {0}
    cand = agg[
        (agg["V_obj"] > min_segment_offer_val) & (~agg["segment_id"].isin(exclude_segments))
    ].reset_index(drop=True)
    if len(cand) == 0:
        empty_seg = pd.DataFrame(columns=["segment_id", "category_id", "rate_pct", "V_mean", "C_bud"])
        empty_sub = pd.DataFrame(columns=["user_id", "category_id", "rate_pct"])
        return empty_seg, empty_sub, {"status": "empty", "expected_score": 0.0, "budget_used": 0.0}

    n_vars = len(cand)
    # Objective: minimize -V_obj
    c_vec = -cand["V_obj"].to_numpy(dtype=np.float64)

    # Build sparse constraint matrix
    rows_idx, cols_idx, vals = [], [], []
    ub_list = []
    r_ptr = 0

    # Constraint 1: at most 1 rate per (segment_id, category_id)
    for _, grp_idx in cand.groupby(["segment_id", "category_id"]).groups.items():
        if len(grp_idx) > 1:
            for j in grp_idx:
                rows_idx.append(r_ptr)
                cols_idx.append(int(j))
                vals.append(1.0)
            ub_list.append(1.0)
            r_ptr += 1

    # Constraint 2: at most max_cats categories per segment_id
    for _, grp_idx in cand.groupby("segment_id").groups.items():
        for j in grp_idx:
            rows_idx.append(r_ptr)
            cols_idx.append(int(j))
            vals.append(1.0)
        ub_list.append(float(max_cats))
        r_ptr += 1

    # Constraint 3: global budget constraint
    c_bud_arr = cand["C_bud"].to_numpy(dtype=np.float64)
    for j in range(n_vars):
        if c_bud_arr[j] > 0:
            rows_idx.append(r_ptr)
            cols_idx.append(j)
            vals.append(c_bud_arr[j])
    ub_list.append(float(budget * budget_safety))
    r_ptr += 1

    A = csc_matrix((vals, (rows_idx, cols_idx)), shape=(r_ptr, n_vars))
    constraints = LinearConstraint(A, lb=-np.inf, ub=np.array(ub_list, dtype=np.float64))
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))
    integrality = np.ones(n_vars, dtype=np.int8)

    res = milp(c=c_vec, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")

    chosen = res.x > 0.5
    seg_offers = cand.loc[chosen].sort_values(["segment_id", "V_mean"], ascending=[True, False]).reset_index(drop=True)

    # Expand segment offers to client-level submission table
    sub_df = (
        user_segments[["user_id", "segment_id"]]
        .merge(seg_offers[["segment_id", "category_id", "rate_pct"]], on="segment_id", how="inner")
        [["user_id", "category_id", "rate_pct"]]
        .sort_values(["user_id", "category_id"])
        .reset_index(drop=True)
    )

    # Estimate marginal budget shadow price (median ROI of lowest-efficiency chosen items)
    pos_cost = seg_offers[seg_offers["C_bud"] > 0]
    shadow_mu = float((pos_cost["V_obj"] / pos_cost["C_bud"]).min()) if len(pos_cost) > 0 else 0.0

    info = {
        "status": "optimal",
        "n_segments_with_offers": int(seg_offers["segment_id"].nunique()),
        "n_segment_offers": int(len(seg_offers)),
        "n_client_offers": int(len(sub_df)),
        "n_clients_covered": int(sub_df["user_id"].nunique()),
        "expected_score_rub": round(float(seg_offers["V_mean"].sum()), 2),
        "robust_obj_rub": round(float(seg_offers["V_obj"].sum()), 2),
        "expected_delta_spend_rub": round(float(seg_offers["delta_spend"].sum()), 2),
        "expected_cashback_rub": round(float(seg_offers["expected_cb"].sum()), 2),
        "budget_used_rub": round(float(seg_offers["C_bud"].sum()), 2),
        "budget_util_pct": round(100.0 * float(seg_offers["C_bud"].sum()) / budget, 2),
        "shadow_price_mu": round(shadow_mu, 4),
    }
    return seg_offers, sub_df, info


def solve_individual_lagrangian(
    vc_df: pd.DataFrame,
    budget: float,
    max_cats: int = 3,
    robust_alpha: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Fast near-exact individual-level solver via Lagrangian dual search on budget multiplier mu >= 0.
    Used as the theoretical upper bound to measure efficiency of segment-level policies.
    """
    df = vc_df.copy()
    df["V_obj"] = df["V_mean"] - robust_alpha * df["V_se"]
    cand = df[df["V_obj"] > 0.0].copy()

    def pick_for_mu(mu: float) -> pd.DataFrame:
        cand["lag"] = cand["V_obj"] - mu * cand["C_bud"]
        pos = cand[cand["lag"] > 0.0]
        if len(pos) == 0:
            return pos
        # Best rate per (user_id, category_id)
        best_r = pos.sort_values("lag", ascending=False).drop_duplicates(["user_id", "category_id"])
        # Top max_cats categories per user_id
        top_c = best_r.groupby("user_id", sort=False).head(max_cats)
        return top_c

    # Check if mu=0 already fits budget
    p0 = pick_for_mu(0.0)
    if float(p0["C_bud"].sum()) <= budget * 0.9999:
        best_pick, best_mu = p0, 0.0
    else:
        lo, hi = 0.0, 20.0
        for _ in range(35):
            mid = 0.5 * (lo + hi)
            pm = pick_for_mu(mid)
            if float(pm["C_bud"].sum()) > budget * 0.9995:
                lo = mid
            else:
                hi = mid
        best_pick, best_mu = pick_for_mu(hi), hi

    sub_df = best_pick[["user_id", "category_id", "rate_pct"]].sort_values(["user_id", "category_id"]).reset_index(drop=True)
    info = {
        "n_client_offers": int(len(sub_df)),
        "n_clients_covered": int(sub_df["user_id"].nunique()),
        "expected_score_rub": round(float(best_pick["V_mean"].sum()), 2),
        "budget_used_rub": round(float(best_pick["C_bud"].sum()), 2),
        "budget_util_pct": round(100.0 * float(best_pick["C_bud"].sum()) / budget, 2),
        "dual_mu": round(best_mu, 4),
    }
    return sub_df, info


def build_naive_baseline_policy(
    s0_df: pd.DataFrame,
    budget: float,
    rate_pct: int = 1,
    max_cats: int = 3,
) -> pd.DataFrame:
    """Naive rule-based baseline: rank (user, cat) by s0 * m_c and assign fixed rate_pct up to budget."""
    d = s0_df[(s0_df["s0_2024"] > 0) & (s0_df["r_max_pct"] >= rate_pct)].copy()
    d["score"] = d["s0_2024"] * d["m_c"]
    d["cost"] = 3.0 * (rate_pct / 100.0) * d["s0_2024"]
    d = d.sort_values("score", ascending=False)
    d = d.groupby("user_id", sort=False).head(max_cats)
    d = d.sort_values("score", ascending=False)
    d["cum_cost"] = d["cost"].cumsum()
    sel = d[d["cum_cost"] <= budget * 0.999][["user_id", "category_id"]].copy()
    sel["rate_pct"] = np.int8(rate_pct)
    return sel.sort_values(["user_id", "category_id"]).reset_index(drop=True)
