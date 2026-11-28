"""
Baseline organic spend models, causal uplift dose-response models, and propensity scorer.

Models implemented:
  1. BaselineSpendModel    : LightGBM Tweedie + shrunk-baseline blend + dedicated Cold-Start head
  2. ParametricOffsetGLM   : L2-regularized Poisson/Log-Link GLM with saturating rate curve r/(r+K)
  3. OffsetLGBMUplift      : Monotonic LightGBM (Poisson loss with init_score = log(mu0))
  4. OffsetCatBoostUplift  : Monotonic CatBoost (Poisson loss with baseline = log(mu0))
  5. UpliftEnsemble        : Weighted ensemble returning both mean uplift and cross-model uncertainty (SE)
  6. PropensityModel       : Estimates P(treated | X, c) and P(rate | treated, c) for unbiased OPE
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

RATE_GRID = [1, 2, 3, 5, 7, 10]

# Compact, high-signal static features for cold-start users (like user_id = 199)
COLD_START_USER_COLS = [
    "age_at_window_end", "is_male", "is_moscow", "is_spb", "is_millionaire_city",
    "log_income", "income_isna", "debt_to_income", "log_debt", "has_debt",
    "num_cards", "tenure_years_2025", "is_salary_client", "salary_day",
    "has_deposit", "segment_ord", "education_ord", "uses_app", "push_opt_in",
    "credit_score", "children_under18_imp", "real_estate_count", "has_dacha",
    "has_car_imp", "has_pet", "is_pensioner", "is_student", "is_self_employed",
    "n_cards_active", "n_credit_cards", "has_credit_card", "log_credit_limit",
    "category_id", "m_c", "r_max_pct", "cat_q4_seas", "cat_24_monthly_total",
    "cat_24_active_user_share", "cal_month", "days_in_month",
]

# Clean, non-redundant feature set for main LightGBM / CatBoost models
RAW_NULL_DUPLICATES = {"income_rub_year", "children_under18", "has_car", "slug", "name"}


def select_model_features(all_feature_cols: list[str], cat_feature_cols: list[str]) -> tuple[list[str], list[str]]:
    """Remove redundant raw/text columns while preserving all clean engineered features."""
    feat_cols = [c for c in all_feature_cols if c not in RAW_NULL_DUPLICATES]
    cat_cols = [c for c in cat_feature_cols if c in feat_cols]
    # Also treat category_id as categorical for tree models
    if "category_id" not in feat_cols:
        feat_cols = ["category_id"] + feat_cols
    if "category_id" not in cat_cols:
        cat_cols = ["category_id"] + cat_cols
    return feat_cols, cat_cols


def prep_lgb_df(df: pd.DataFrame, feat_cols: list[str], cat_cols: list[str], cat_categories: dict | None = None):
    """Prepare DataFrame with consistent pandas Categorical dtypes for LightGBM."""
    X = df[feat_cols].copy()
    cats_out = {} if cat_categories is None else cat_categories
    for c in cat_cols:
        s = X[c].astype(str)
        if cat_categories is None:
            cat_type = pd.CategoricalDtype(categories=sorted(s.unique().tolist()))
            cats_out[c] = cat_type
        X[c] = s.astype(cats_out[c])
    return X, cats_out


def prep_cb_df(df: pd.DataFrame, feat_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Prepare DataFrame for CatBoost (string categoricals, float32 numerics)."""
    X = df[feat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return X


class BaselineSpendModel:
    """
    Predicts organic monthly spend E[Y(0) | X] on untreated rows.
    Combines:
      - Main LightGBM Tweedie model (for users with transaction history)
      - Dedicated Cold-Start LightGBM Tweedie model (for users with 0 history, e.g. user_id=199)
      - Optional calibration blend with hist_shrunk_baseline
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.feat_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.cat_categories: dict = {}
        self.main_model: lgb.LGBMRegressor | None = None
        self.cold_model: lgb.LGBMRegressor | None = None
        self.cold_cat_categories: dict = {}
        self.blend_w: float = 0.65
        self.cal_scale: float = 1.0

    def fit(
        self,
        train_df: pd.DataFrame,
        feat_cols: list[str],
        cat_cols: list[str],
        val_df: pd.DataFrame | None = None,
    ) -> "BaselineSpendModel":
        self.feat_cols = list(feat_cols)
        self.cat_cols = list(cat_cols)

        tr_ctrl = train_df[train_df["is_treated"] == 0].reset_index(drop=True)
        X_tr, self.cat_categories = prep_lgb_df(tr_ctrl, self.feat_cols, self.cat_cols)
        y_tr = tr_ctrl["target_spend"].to_numpy(dtype=np.float64)

        eval_set = None
        callbacks = [lgb.log_evaluation(0)]
        if val_df is not None:
            va_ctrl = val_df[val_df["is_treated"] == 0].reset_index(drop=True)
            X_va, _ = prep_lgb_df(va_ctrl, self.feat_cols, self.cat_cols, self.cat_categories)
            y_va = va_ctrl["target_spend"].to_numpy(dtype=np.float64)
            eval_set = [(X_va, y_va)]
            callbacks.append(lgb.early_stopping(40, verbose=False))

        self.main_model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.5,
            n_estimators=700 if val_df is not None else 450,
            learning_rate=0.04,
            num_leaves=47,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.main_model.fit(X_tr, y_tr, eval_set=eval_set, callbacks=callbacks)

        # Tune blend weight with hist_shrunk_baseline on val if provided
        if val_df is not None:
            va_ctrl = val_df[val_df["is_treated"] == 0].reset_index(drop=True)
            raw_pred = np.clip(self.main_model.predict(X_va), 0.0, None)
            base_pred = va_ctrl["hist_shrunk_baseline"].to_numpy(dtype=np.float64)
            best_mae, best_w = 1e18, 0.7
            for w in np.linspace(0.0, 1.0, 21):
                p = w * raw_pred + (1.0 - w) * base_pred
                mae = float(np.mean(np.abs(y_va - p)))
                if mae < best_mae:
                    best_mae, best_w = mae, float(w)
            self.blend_w = best_w
            p_va = self.blend_w * raw_pred + (1.0 - self.blend_w) * base_pred
            # Gentle global calibration for exact unbiasedness
            self.cal_scale = float(np.clip(y_va.sum() / max(p_va.sum(), 1e-9), 0.92, 1.08))

        # Cold-start model using ONLY static user + card + category features
        cold_cat_cols = ["category_id"]
        X_tr_cold, self.cold_cat_categories = prep_lgb_df(tr_ctrl, COLD_START_USER_COLS, cold_cat_cols)
        self.cold_model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.5,
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=self.seed + 1,
            n_jobs=-1,
            verbose=-1,
        )
        self.cold_model.fit(X_tr_cold, y_tr)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = prep_lgb_df(df, self.feat_cols, self.cat_cols, self.cat_categories)
        p_main = np.clip(self.main_model.predict(X), 0.0, None)
        p_base = df["hist_shrunk_baseline"].to_numpy(dtype=np.float64)
        pred = (self.blend_w * p_main + (1.0 - self.blend_w) * p_base) * self.cal_scale

        # Override rows where user has zero prior transaction history (e.g., user_id=199)
        cold_mask = (df["hist_user_has_any_tx"].to_numpy() == 0)
        if cold_mask.any():
            X_cold, _ = prep_lgb_df(df.loc[cold_mask], COLD_START_USER_COLS, ["category_id"], self.cold_cat_categories)
            pred[cold_mask] = np.clip(self.cold_model.predict(X_cold), 0.0, None)

        # Dampen predicted organic spend for clearly inactive/churned users (recency >= 4 months)
        rec = df["hist_user_recency_months"].to_numpy()
        has_tx = df["hist_user_has_any_tx"].to_numpy()
        churn_mask = (has_tx == 1) & (rec >= 4)
        if churn_mask.any():
            # Keep tiny residual probability rather than hard zero unless very stale
            damp = np.where(rec[churn_mask] >= 6, 0.02, 0.10)
            pred[churn_mask] = np.minimum(pred[churn_mask], p_main[churn_mask] * damp)

        return np.clip(pred, 0.0, None)


class ParametricOffsetGLM:
    """
    L2-regularized Poisson/Log-Link GLM with fixed offset log(mu0_hat):
        E[Y | X, c, r] = mu0_hat * exp( f(r) * (beta_c + gamma^T x_u) + alpha_c * g(r) )
    where f(r) = r / (r + K) captures smooth concave saturation in rate_pct and g(r) = r / 10
    allows fine-tuning curvature per category.
    Low variance, guaranteed zero uplift at r=0, exact monotonicity, fast optimization via L-BFGS-B.
    """

    USER_ELAST_COLS = [
        "is_salary_client", "segment_ord", "log_income", "log_tot_spend_24",
        "sow_24", "tenure_years_2025", "age_at_window_end", "credit_score",
        "num_cards", "uses_app", "push_opt_in", "has_deposit", "has_credit_card",
        "is_student", "is_self_employed", "is_pensioner", "log_hist_shrunk_baseline",
        "cat_share_24", "online_share_24_uc", "credit_share_24_uc",
    ]

    def __init__(self, hill_k: float = 4.5, l2_reg: float = 15.0):
        self.hill_k = hill_k
        self.l2_reg = l2_reg
        self.cat_ids: list[int] = []
        self.scaler = StandardScaler()
        self.theta: np.ndarray | None = None

    def _rate_basis(self, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = rate.astype(np.float64)
        f1 = r / (r + self.hill_k)          # concave Hill saturation, f1(0)=0
        f2 = np.minimum(r, 5.0) / 5.0       # linear-then-flat at 5%, f2(0)=0
        return f1, f2

    def _design_matrix(self, df: pd.DataFrame, rate: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        f1, f2 = self._rate_basis(rate)
        n = len(df)
        n_c = len(self.cat_ids)
        cat_to_pos = {cid: i for i, cid in enumerate(self.cat_ids)}
        c_idx = df["category_id"].map(cat_to_pos).to_numpy()

        # Category-specific Hill & piecewise slopes
        C1 = np.zeros((n, n_c), dtype=np.float64)
        C2 = np.zeros((n, n_c), dtype=np.float64)
        rows = np.arange(n)
        C1[rows, c_idx] = f1
        C2[rows, c_idx] = f2

        # User heterogeneity interacted with f1(r)
        U_raw = df[self.USER_ELAST_COLS].fillna(0.0).to_numpy(dtype=np.float64)
        U_std = self.scaler.fit_transform(U_raw) if fit_scaler else self.scaler.transform(U_raw)
        U_int = U_std * f1[:, None]

        # Global control intercept adjustment (for untreated rows, f1=f2=0)
        return np.hstack([C1, C2, U_int])

    def fit(self, df: pd.DataFrame, mu0: np.ndarray) -> "ParametricOffsetGLM":
        self.cat_ids = sorted(df["category_id"].unique().tolist())
        # Fit on active rows (mu0 > 1.0) so log-offset is well-conditioned; keep all treated + active control
        mask = (mu0 > 5.0) | (df["is_treated"].to_numpy() == 1)
        sub = df.loc[mask].reset_index(drop=True)
        mu0_sub = np.clip(mu0[mask], 5.0, None)
        y = sub["target_spend"].to_numpy(dtype=np.float64)
        rate = sub["rate_pct"].to_numpy(dtype=np.float64)

        # Downweight giant 200k outliers softly in Poisson deviance via sqrt-stabilized weights
        # Wait: exact Poisson deviance already has variance proportional to mu, we just cap extreme weights
        Z = self._design_matrix(sub, rate, fit_scaler=True)
        # Scale objective by 1 / mean(mu0) for numerical stability
        scale = float(np.mean(mu0_sub)) * len(sub)
        w = 1.0 / np.sqrt(mu0_sub + 500.0)  # balances small vs large spenders for accurate relative uplift
        w = w / np.mean(w)

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(Z @ theta, -2.0, 3.0)
            pred = mu0_sub * np.exp(eta)
            # Weighted Poisson deviance (up to constant) + L2 regularization
            resid = pred - y
            loss = float(np.sum(w * (pred - y * np.log(pred + 1e-9))) / scale) + 0.5 * self.l2_reg * float(np.sum(theta ** 2)) / len(sub)
            grad = (Z.T @ (w * resid)) / scale + (self.l2_reg / len(sub)) * theta
            return loss, grad

        res = minimize(
            loss_and_grad,
            x0=np.zeros(Z.shape[1], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-10},
        )
        self.theta = res.x
        return self

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        """Return predicted relative uplift u(x, c, r) = E[Y(r)]/E[Y(0)] - 1."""
        r = np.asarray(rate, dtype=np.float64)
        Z = self._design_matrix(df, r, fit_scaler=False)
        eta = np.clip(Z @ self.theta, -0.3, 2.5)
        u = np.expm1(eta)
        # Enforce non-negative uplift for r > 0 and exact 0 at r == 0
        u = np.where(r <= 0, 0.0, np.clip(u, 0.0, 5.0))
        return u


class OffsetLGBMUplift:
    """
    Monotonic LightGBM S-Learner with Poisson loss and fixed offset init_score = log(mu0).
    Learns g(x, c, r) such that E[Y | X, r] = mu0 * exp(g(x, c, r)).
    Enforces monotone_constraints = +1 on rate features.
    """

    RATE_FEATS = ["rate_pct", "rate_sat5", "rate_log1p"]

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.feat_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.cat_categories: dict = {}
        self.model: lgb.LGBMRegressor | None = None

    def _add_rate_cols(self, df: pd.DataFrame, rate: np.ndarray | None = None) -> pd.DataFrame:
        out = df.copy()
        if rate is not None:
            r = np.asarray(rate, dtype=np.float32)
            out["rate_pct"] = r
            out["rate_sat5"] = np.minimum(r, 5.0)
            out["rate_log1p"] = np.log1p(r)
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        mu0_tr: np.ndarray,
        base_feat_cols: list[str],
        cat_cols: list[str],
        val_df: pd.DataFrame | None = None,
        mu0_va: np.ndarray | None = None,
    ) -> "OffsetLGBMUplift":
        self.feat_cols = list(base_feat_cols) + self.RATE_FEATS
        self.cat_cols = list(cat_cols)

        # Keep rows with positive baseline or treated so Poisson offset is informative
        tr_mask = (mu0_tr > 5.0) | (train_df["is_treated"].to_numpy() == 1)
        tr_sub = train_df.loc[tr_mask].reset_index(drop=True)
        init_tr = np.log(np.clip(mu0_tr[tr_mask], 5.0, None))
        y_tr = tr_sub["target_spend"].to_numpy(dtype=np.float64)
        # Mild weight balancing so treated rows have strong gradient signal without distorting control anchor
        w_tr = np.where(tr_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_tr[tr_mask], 50.0, None) + 500.0)
        w_tr = w_tr / np.mean(w_tr)

        X_tr, self.cat_categories = prep_lgb_df(tr_sub, self.feat_cols, self.cat_cols)
        mono = [1 if c in self.RATE_FEATS else 0 for c in self.feat_cols]

        eval_set = None
        eval_init_score = None
        eval_sample_weight = None
        callbacks = [lgb.log_evaluation(0)]
        if val_df is not None and mu0_va is not None:
            va_mask = (mu0_va > 5.0) | (val_df["is_treated"].to_numpy() == 1)
            va_sub = val_df.loc[va_mask].reset_index(drop=True)
            X_va, _ = prep_lgb_df(va_sub, self.feat_cols, self.cat_cols, self.cat_categories)
            y_va = va_sub["target_spend"].to_numpy(dtype=np.float64)
            init_va = np.log(np.clip(mu0_va[va_mask], 5.0, None))
            w_va = np.where(va_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_va[va_mask], 50.0, None) + 500.0)
            w_va = w_va / np.mean(w_va)
            eval_set = [(X_va, y_va)]
            eval_init_score = [init_va]
            eval_sample_weight = [w_va]
            callbacks.append(lgb.early_stopping(40, verbose=False))

        self.model = lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=600 if val_df is not None else 350,
            learning_rate=0.03,
            num_leaves=23,
            max_depth=5,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=3.0,
            reg_lambda=15.0,
            monotone_constraints=mono,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            init_score=init_tr,
            eval_set=eval_set,
            eval_init_score=eval_init_score,
            eval_sample_weight=eval_sample_weight,
            callbacks=callbacks,
        )
        return self

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        r = np.asarray(rate, dtype=np.float64)
        df_0 = self._add_rate_cols(df, np.zeros(len(df)))
        df_r = self._add_rate_cols(df, r)
        X_0, _ = prep_lgb_df(df_0, self.feat_cols, self.cat_cols, self.cat_categories)
        X_r, _ = prep_lgb_df(df_r, self.feat_cols, self.cat_cols, self.cat_categories)
        # Raw log-space margin difference (cancels out any residual baseline drift!)
        g_0 = self.model.predict(X_0, raw_score=True)
        g_r = self.model.predict(X_r, raw_score=True)
        u = np.expm1(np.clip(g_r - g_0, -0.2, 2.5))
        return np.where(r <= 0, 0.0, np.clip(u, 0.0, 5.0))


class OffsetCatBoostUplift:
    """
    Monotonic CatBoost S-Learner with Poisson loss and baseline = log(mu0).
    Uses symmetric (oblivious) trees which excel at capturing user x category x rate interactions
    with strong implicit regularization on 13.6k treated observations.
    """

    RATE_FEATS = ["rate_pct", "rate_sat5", "rate_log1p"]

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.feat_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.model: CatBoostRegressor | None = None

    def _add_rate_cols(self, df: pd.DataFrame, rate: np.ndarray | None = None) -> pd.DataFrame:
        out = df.copy()
        if rate is not None:
            r = np.asarray(rate, dtype=np.float32)
            out["rate_pct"] = r
            out["rate_sat5"] = np.minimum(r, 5.0)
            out["rate_log1p"] = np.log1p(r)
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        mu0_tr: np.ndarray,
        base_feat_cols: list[str],
        cat_cols: list[str],
        val_df: pd.DataFrame | None = None,
        mu0_va: np.ndarray | None = None,
    ) -> "OffsetCatBoostUplift":
        from catboost import Pool

        self.feat_cols = list(base_feat_cols) + self.RATE_FEATS
        self.cat_cols = list(cat_cols)

        tr_mask = (mu0_tr > 5.0) | (train_df["is_treated"].to_numpy() == 1)
        tr_sub = train_df.loc[tr_mask].reset_index(drop=True)
        init_tr = np.log(np.clip(mu0_tr[tr_mask], 5.0, None))
        y_tr = tr_sub["target_spend"].to_numpy(dtype=np.float64)
        w_tr = np.where(tr_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_tr[tr_mask], 50.0, None) + 500.0)
        w_tr = w_tr / np.mean(w_tr)

        X_tr = prep_cb_df(tr_sub, self.feat_cols, self.cat_cols)
        tr_pool = Pool(X_tr, label=y_tr, cat_features=self.cat_cols, weight=w_tr, baseline=init_tr)

        eval_pool = None
        if val_df is not None and mu0_va is not None:
            va_mask = (mu0_va > 5.0) | (val_df["is_treated"].to_numpy() == 1)
            va_sub = val_df.loc[va_mask].reset_index(drop=True)
            X_va = prep_cb_df(va_sub, self.feat_cols, self.cat_cols)
            y_va = va_sub["target_spend"].to_numpy(dtype=np.float64)
            init_va = np.log(np.clip(mu0_va[va_mask], 5.0, None))
            w_va = np.where(va_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_va[va_mask], 50.0, None) + 500.0)
            w_va = w_va / np.mean(w_va)
            eval_pool = Pool(X_va, label=y_va, cat_features=self.cat_cols, weight=w_va, baseline=init_va)

        mono = [1 if c in self.RATE_FEATS else 0 for c in self.feat_cols]
        self.model = CatBoostRegressor(
            loss_function="Poisson",
            iterations=450 if eval_pool is not None else 350,
            learning_rate=0.05,
            depth=5,
            l2_leaf_reg=15.0,
            monotone_constraints=mono,
            random_seed=self.seed,
            thread_count=-1,
            verbose=False,
        )
        self.model.fit(
            tr_pool,
            eval_set=eval_pool,
            early_stopping_rounds=40 if eval_pool is not None else None,
            use_best_model=eval_pool is not None,
        )
        return self

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        from catboost import Pool

        r = np.asarray(rate, dtype=np.float64)
        X_0 = prep_cb_df(self._add_rate_cols(df, np.zeros(len(df))), self.feat_cols, self.cat_cols)
        X_r = prep_cb_df(self._add_rate_cols(df, r), self.feat_cols, self.cat_cols)
        p0 = self.model.predict(Pool(X_0, cat_features=self.cat_cols), prediction_type="RawFormulaVal")
        pr = self.model.predict(Pool(X_r, cat_features=self.cat_cols), prediction_type="RawFormulaVal")
        u = np.expm1(np.clip(pr - p0, -0.2, 2.5))
        return np.where(r <= 0, 0.0, np.clip(u, 0.0, 5.0))


class OffsetXGBUplift:
    """
    Monotonic XGBoost S-Learner with Poisson loss and base_margin = log(mu0).
    Uses depth-wise trees with strong L1/L2 regularization and native categorical support.
    """

    RATE_FEATS = ["rate_pct", "rate_sat5", "rate_log1p"]

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.feat_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.cat_categories: dict = {}
        self.model: xgb.XGBRegressor | None = None

    def _add_rate_cols(self, df: pd.DataFrame, rate: np.ndarray | None = None) -> pd.DataFrame:
        out = df.copy()
        if rate is not None:
            r = np.asarray(rate, dtype=np.float32)
            out["rate_pct"] = r
            out["rate_sat5"] = np.minimum(r, 5.0)
            out["rate_log1p"] = np.log1p(r)
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        mu0_tr: np.ndarray,
        base_feat_cols: list[str],
        cat_cols: list[str],
        val_df: pd.DataFrame | None = None,
        mu0_va: np.ndarray | None = None,
    ) -> "OffsetXGBUplift":
        self.feat_cols = list(base_feat_cols) + self.RATE_FEATS
        self.cat_cols = list(cat_cols)

        tr_mask = (mu0_tr > 5.0) | (train_df["is_treated"].to_numpy() == 1)
        tr_sub = train_df.loc[tr_mask].reset_index(drop=True)
        init_tr = np.log(np.clip(mu0_tr[tr_mask], 5.0, None))
        y_tr = tr_sub["target_spend"].to_numpy(dtype=np.float64)
        w_tr = np.where(tr_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_tr[tr_mask], 50.0, None) + 500.0)
        w_tr = w_tr / np.mean(w_tr)

        X_tr, self.cat_categories = prep_lgb_df(tr_sub, self.feat_cols, self.cat_cols)
        mono = tuple(1 if c in self.RATE_FEATS else 0 for c in self.feat_cols)

        fit_kwargs = {
            "sample_weight": w_tr,
            "base_margin": init_tr,
            "verbose": False,
        }
        use_es = val_df is not None and mu0_va is not None
        if use_es:
            va_mask = (mu0_va > 5.0) | (val_df["is_treated"].to_numpy() == 1)
            va_sub = val_df.loc[va_mask].reset_index(drop=True)
            X_va, _ = prep_lgb_df(va_sub, self.feat_cols, self.cat_cols, self.cat_categories)
            y_va = va_sub["target_spend"].to_numpy(dtype=np.float64)
            init_va = np.log(np.clip(mu0_va[va_mask], 5.0, None))
            w_va = np.where(va_sub["is_treated"].to_numpy() == 1, 3.0, 1.0) / np.sqrt(np.clip(mu0_va[va_mask], 50.0, None) + 500.0)
            w_va = w_va / np.mean(w_va)
            fit_kwargs["eval_set"] = [(X_va, y_va)]
            fit_kwargs["sample_weight_eval_set"] = [w_va]
            fit_kwargs["base_margin_eval_set"] = [init_va]

        self.model = xgb.XGBRegressor(
            objective="count:poisson",
            n_estimators=550 if use_es else 320,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=60,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=3.0,
            reg_lambda=20.0,
            monotone_constraints=mono,
            enable_categorical=True,
            tree_method="hist",
            early_stopping_rounds=35 if use_es else None,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.model.fit(X_tr, y_tr, **fit_kwargs)
        return self

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        r = np.asarray(rate, dtype=np.float64)
        X_0, _ = prep_lgb_df(self._add_rate_cols(df, np.zeros(len(df))), self.feat_cols, self.cat_cols, self.cat_categories)
        X_r, _ = prep_lgb_df(self._add_rate_cols(df, r), self.feat_cols, self.cat_cols, self.cat_categories)
        # Predict with base_margin = 0 -> returns exp(g(x,c,r)) directly!
        zeros = np.zeros(len(df), dtype=np.float64)
        p0 = np.clip(self.model.predict(X_0, base_margin=zeros), 1e-6, None)
        pr = np.clip(self.model.predict(X_r, base_margin=zeros), 1e-6, None)
        u = (pr / p0) - 1.0
        return np.where(r <= 0, 0.0, np.clip(u, 0.0, 5.0))


class BaggedStackingUplift:
    """
    True K-Fold Group-Bagged Stacking Ensemble across 4 diverse model families:
      Level 1 (Bagged across n_folds user-grouped folds):
        - ParametricOffsetGLM (smooth Hill saturating curve)
        - OffsetLGBMUplift    (leaf-wise monotonic GBDT)
        - OffsetXGBUplift     (depth-wise monotonic GBDT)
        - OffsetCatBoostUplift (symmetric oblivious monotonic GBDT)
      Level 2 (Stacking Meta-Learner):
        - Simplex-constrained Poisson Deviance optimizer on Out-Of-Fold treated predictions
          (automatically learns optimal non-negative stacking weights summing to 1 + gentle calibration).
      Uncertainty (SE):
        - Computed across BOTH model families and bagged fold estimators for robust optimization.
    """

    def __init__(self, n_folds: int = 3, seed: int = 42):
        self.n_folds = n_folds
        self.seed = seed
        self.fold_models: dict[str, list] = {"glm": [], "lgbm": [], "xgb": [], "catboost": []}
        self.meta_weights: dict[str, float] = {"glm": 0.25, "lgbm": 0.25, "xgb": 0.25, "catboost": 0.25}
        self.oof_metrics: dict = {}

    def fit(
        self,
        df: pd.DataFrame,
        mu0: np.ndarray,
        base_feat_cols: list[str],
        cat_cols: list[str],
    ) -> "BaggedStackingUplift":
        gkf = GroupKFold(n_splits=self.n_folds)
        groups = df["user_id"].to_numpy()
        rates_all = df["rate_pct"].to_numpy()

        oof_preds = {k: np.zeros(len(df), dtype=np.float64) for k in self.fold_models}
        self.fold_models = {k: [] for k in self.fold_models}

        for f_idx, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=groups)):
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            va_df = df.iloc[va_idx].reset_index(drop=True)
            mu0_tr = mu0[tr_idx]
            mu0_va = mu0[va_idx]
            f_seed = self.seed + 100 * f_idx

            m_glm = ParametricOffsetGLM(hill_k=4.5, l2_reg=15.0).fit(tr_df, mu0_tr)
            m_lgb = OffsetLGBMUplift(seed=f_seed).fit(tr_df, mu0_tr, base_feat_cols, cat_cols, val_df=va_df, mu0_va=mu0_va)
            m_xgb = OffsetXGBUplift(seed=f_seed).fit(tr_df, mu0_tr, base_feat_cols, cat_cols, val_df=va_df, mu0_va=mu0_va)
            m_cb = OffsetCatBoostUplift(seed=f_seed).fit(tr_df, mu0_tr, base_feat_cols, cat_cols, val_df=va_df, mu0_va=mu0_va)

            for k, mdl in [("glm", m_glm), ("lgbm", m_lgb), ("xgb", m_xgb), ("catboost", m_cb)]:
                self.fold_models[k].append(mdl)
                oof_preds[k][va_idx] = mdl.predict_uplift(va_df, rates_all[va_idx])

        # Level-2 Stacking Meta-Learner: optimize non-negative simplex weights on OOF treated Poisson deviance
        tr_mask = df["is_treated"].to_numpy() == 1
        y_t = df.loc[tr_mask, "target_spend"].to_numpy(dtype=np.float64)
        mu0_t = np.clip(mu0[tr_mask], 5.0, None)
        names = list(self.fold_models.keys())
        U_oof = np.column_stack([oof_preds[k][tr_mask] for k in names])

        def meta_loss(w_raw: np.ndarray) -> float:
            w = np.exp(w_raw - np.max(w_raw))
            w = w / np.sum(w)
            u_blend = U_oof @ w
            pred = np.clip(mu0_t * (1.0 + u_blend), 1e-6, None)
            # Poisson deviance + tiny entropy regularization toward diverse weights
            dev = float(np.mean(pred - y_t * np.log(pred)))
            reg = 5.0 * float(np.sum((w - 0.25) ** 2))
            return dev + reg

        res = minimize(meta_loss, x0=np.zeros(len(names)), method="Nelder-Mead", options={"maxiter": 400})
        w_opt = np.exp(res.x - np.max(res.x))
        w_opt = w_opt / np.sum(w_opt)
        self.meta_weights = {k: round(float(v), 4) for k, v in zip(names, w_opt)}

        # Record OOF Poisson deviance per family vs Stacked Meta-Model
        y_safe = np.maximum(y_t, 1e-9)
        for idx_k, k in enumerate(names):
            p = np.clip(mu0_t * (1.0 + U_oof[:, idx_k]), 1e-6, None)
            dev = float(2.0 * np.mean(np.where(y_t > 0, y_t * np.log(y_safe / p) - (y_t - p), p)))
            self.oof_metrics[k] = round(dev, 2)
        p_st = np.clip(mu0_t * (1.0 + U_oof @ w_opt), 1e-6, None)
        self.oof_metrics["stacked"] = round(float(2.0 * np.mean(np.where(y_t > 0, y_t * np.log(y_safe / p_st) - (y_t - p_st), p_st))), 2)
        return self

    def predict_family(self, family: str, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        """Return bagged average prediction for a single model family."""
        preds = [m.predict_uplift(df, rate) for m in self.fold_models[family]]
        return np.mean(preds, axis=0)

    def predict_uplift_with_se(self, df: pd.DataFrame, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fam_means = {}
        all_fold_preds = []
        for k, mdls in self.fold_models.items():
            f_preds = [m.predict_uplift(df, rate) for m in mdls]
            fam_means[k] = np.mean(f_preds, axis=0)
            all_fold_preds.extend(f_preds)
        mean_u = sum(self.meta_weights[k] * fam_means[k] for k in self.fold_models)
        # Combined epistemic uncertainty across families + bagged folds
        fam_std = np.std(np.vstack(list(fam_means.values())), axis=0, ddof=1)
        fold_std = np.std(np.vstack(all_fold_preds), axis=0, ddof=1)
        se_u = 0.6 * fam_std + 0.4 * fold_std
        return mean_u, se_u

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        u, _ = self.predict_uplift_with_se(df, rate)
        return u


class UpliftEnsemble:
    """Weighted blend of Parametric GLM + Monotonic LightGBM + Monotonic CatBoost + cross-model uncertainty."""

    def __init__(self, models: dict, weights: dict[str, float]):
        self.models = models
        total = sum(weights.values())
        self.weights = {k: v / total for k, v in weights.items()}

    def predict_uplift_with_se(self, df: pd.DataFrame, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = {k: m.predict_uplift(df, rate) for k, m in self.models.items()}
        mean_u = sum(self.weights[k] * preds[k] for k in self.models)
        if len(preds) > 1:
            stack = np.vstack(list(preds.values()))
            se_u = np.std(stack, axis=0, ddof=1)
        else:
            se_u = np.zeros_like(mean_u)
        return mean_u, se_u

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        u, _ = self.predict_uplift_with_se(df, rate)
        return u


class PropensityModel:
    """
    Estimates P(rate_pct = r | X, c) in offers_log.csv for unbiased Off-Policy Evaluation (SNIPS / DR-OPE):
      P(rate = r | X, c) = P(is_treated = 1 | X, c) * P(rate = r | is_treated = 1, c)
    """

    PROP_COLS = [
        "has_s24", "log_s24_mean", "m24_active", "hist_cat_active_last3",
        "hist_user_has_any_tx", "hist_user_active_last3", "cat_share_24",
    ]

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.treat_clf: Pipeline | None = None
        self.rate_dist_by_cat: dict[int, dict[int, float]] = {}

    def fit(self, df: pd.DataFrame) -> "PropensityModel":
        cols_num = self.PROP_COLS
        cols_cat = ["category_id"]
        pre = ColumnTransformer([
            ("num", StandardScaler(), cols_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cols_cat),
        ])
        self.treat_clf = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=self.seed)),
        ])
        X = df[cols_num + cols_cat].fillna(0.0)
        y = df["is_treated"].to_numpy()
        self.treat_clf.fit(X, y)

        # Conditional rate distribution given treated & category_id (nearly uniform over allowed grid)
        tr = df[df["is_treated"] == 1]
        for cid, grp in tr.groupby("category_id"):
            vc = grp["rate_pct"].value_counts(normalize=True).to_dict()
            self.rate_dist_by_cat[int(cid)] = {int(k): float(v) for k, v in vc.items()}
        return self

    def predict_propensity(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        X = df[self.PROP_COLS + ["category_id"]].fillna(0.0)
        p_treat = np.clip(self.treat_clf.predict_proba(X)[:, 1], 0.002, 0.5)
        r_arr = np.asarray(rate, dtype=int)
        c_arr = df["category_id"].to_numpy(dtype=int)
        p_r_given_t = np.array([
            self.rate_dist_by_cat.get(int(c), {}).get(int(r), 0.0) if r > 0 else 0.0
            for c, r in zip(c_arr, r_arr)
        ], dtype=np.float64)
        return np.where(r_arr == 0, 1.0 - p_treat, p_treat * p_r_given_t)
