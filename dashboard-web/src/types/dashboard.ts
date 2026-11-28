export interface CategoryItem {
  category_id: number;
  slug: string;
  name: string;
  m_c: number;
  r_max_pct: number;
  cat_q4_seas: number;
}

export interface SegmentSummary {
  segment_id: number;
  segment_name: string;
  segment_description: string;
  n_users: number;
  share_users_pct: number;
  mean_age: number;
  median_income_k: number;
  mean_spend24_mo_k: number;
  salary_share_pct: number;
  mass_share_pct: number;
  mean_elast_2pct: number;
  sh_travel_pct: number;
  sh_dining_pct: number;
  sh_auto_pct: number;
  sh_fashion_pct: number;
  sh_digital_pct: number;
  n_offers_assigned: number;
  assigned_offers: string;
  expected_score_rub: number;
  direct_pnl_rub: number;
  expected_delta_spend_rub: number;
  expected_cashback_rub: number;
  budget_used_rub: number;
}

export interface SegmentOffer {
  segment_id: number;
  segment_name: string;
  category_id: number;
  slug: string;
  name: string;
  rate_pct: number;
  m_c: number;
  r_max_pct: number;
  n_users: number;
  delta_spend: number;
  expected_cb: number;
  C_bud: number;
  V_mean: number;
  direct_pnl_rub: number;
}

export interface SegmentCategoryRate {
  segment_id: number;
  segment_name: string;
  category_id: number;
  name: string;
  rate_pct: number;
  n_users: number;
  mean_uplift_pct: number;
  total_mu0_3m_rub: number;
  total_delta_spend_rub: number;
  total_expected_cb_rub: number;
  total_budget_cost_rub: number;
  total_expected_score_rub: number;
  total_direct_pnl_rub: number;
}

export interface PolicyComparisonRow {
  strategy: string;
  n_offers: number;
  n_users_covered: number;
  budget_used_rub: number;
  dm_score_rub: number;
  snips_score_rub: number;
  dr_score_rub: number;
  dr_boot32_mean_rub: number;
  dr_boot32_std_rub: number;
  matched_logged_rows: number;
}

export interface KSweepRow {
  K_total: number;
  K_active: number;
  silhouette: number;
  davies_bouldin: number;
  tree_fidelity: number;
  unique_active_bundles: number;
  expected_score_rub: number;
  budget_util_pct: number;
}

export interface FeatureImportanceRow {
  feature: string;
  importance_gain: number;
}

export interface CompactUser {
  user_id: number;
  segment_id: number;
  age_at_window_end: number;
  income_k: number;
  is_salary_client: number;
  elast_pct: number;
}

export interface CategoryCorrelations {
  category_ids: number[];
  matrix: number[][];
}

export interface DashboardData {
  budget_limit_rub: number;
  lambda_client: number;
  n_total_users: number;
  categories: CategoryItem[];
  segments: SegmentSummary[];
  offers: SegmentOffer[];
  rates: SegmentCategoryRate[];
  feature_importance: FeatureImportanceRow[];
  stacking_weights: Record<string, number>;
  policy_val_comparison: PolicyComparisonRow[];
  k_sweep: KSweepRow[];
  users_compact: CompactUser[];
  category_correlations?: CategoryCorrelations | null;
}
