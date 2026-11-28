"""
Reproducible, leak-free dataset builder for the T-Bank x HSE Cashback Hackathon.

Reads raw files from `hackathon_cashback/` without modifying them and writes
clean, validated, ready-to-train ML datasets to `final_data/`:
  - users_clean.parquet / .csv      : 1,535 cleaned users with card + 2024 organic features
  - categories_clean.parquet / .csv : 22 eligible categories + 2024 seasonality profiles
  - budget_s0_2024.parquet / .csv   : Exact 2024 monthly organic base matching check_submission.py
  - panel_monthly.parquet           : Lossless 1,535 x 21 x 22 monthly panel (2024-01..2025-09)
  - train_dataset.parquet           : Point-in-time leak-free ML table (2025-01..2025-06)
  - val_dataset.parquet             : Point-in-time leak-free ML table (2025-07..2025-09)
  - inference_q4_dataset.parquet    : Point-in-time leak-free feature table for Q4 2025 (cutoff 2025-09)
  - dataset_metadata.json           : Column roles, budget constants, and integrity checksums
"""

from __future__ import annotations

import json
import calendar
from pathlib import Path
import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parent.parent / "hackathon_cashback"
OUT_DIR = Path(__file__).resolve().parent.parent / "final_data"

ALL_MONTHS = [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 10)]
MONTH_TO_IDX = {m: i + 1 for i, m in enumerate(ALL_MONTHS)}  # 1..21
TRAIN_MONTHS = [f"2025-{m:02d}" for m in range(1, 7)]        # 2025-01..2025-06 (6 months)
VAL_MONTHS = [f"2025-{m:02d}" for m in range(7, 10)]         # 2025-07..2025-09 (3 months)

# Exact canonical city mapping for all 58 observed strings in users.csv
CITY_ALIAS_MAP = {
    "москва": "Москва",
    "санкт-петербург": "Санкт-Петербург",
    "спб": "Санкт-Петербург",
    "ростов на дону": "Ростов-на-Дону",
    "ростов-на-дону": "Ростов-на-Дону",
    "нижний новгород": "Нижний Новгород",
    "набережные челны": "Набережные Челны",
    "омск": "Омск",
    "самара": "Самара",
    "сочи": "Сочи",
    "ульяновск": "Ульяновск",
    "чебоксары": "Чебоксары",
    "томск": "Томск",
    "челябинск": "Челябинск",
}

MILLIONAIRE_CITIES = {
    "Москва", "Санкт-Петербург", "Новосибирск", "Екатеринбург", "Казань",
    "Нижний Новгород", "Челябинск", "Красноярск", "Самара", "Уфа",
    "Ростов-на-Дону", "Омск", "Краснодар", "Воронеж", "Пермь", "Волгоград",
}


def clean_city(s: pd.Series) -> pd.Series:
    stripped = s.astype("string").str.strip()
    lowered = stripped.str.lower()
    mapped = lowered.map(CITY_ALIAS_MAP)
    return mapped.fillna(stripped)


def clean_users(users_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean typos and preserve missingness flags without dropping any users."""
    u = users_raw.copy()

    # 1. Gender normalization
    gender_map = {"female": "Female", "f": "Female", "male": "Male", "m": "Male"}
    u["gender"] = u["gender"].astype("string").str.strip().str.lower().map(gender_map)
    assert u["gender"].notna().all(), "Unexpected gender value found"
    u["is_male"] = (u["gender"] == "Male").astype("int8")

    # 2. City normalization + city tier
    u["home_city"] = clean_city(u["home_city"])
    u["region"] = u["region"].astype("string").str.strip()
    u["is_moscow"] = (u["home_city"] == "Москва").astype("int8")
    u["is_spb"] = (u["home_city"] == "Санкт-Петербург").astype("int8")
    u["is_millionaire_city"] = u["home_city"].isin(MILLIONAIRE_CITIES).astype("int8")

    # 3. Education, marital, housing normalization + explicit missing indicators
    for col in ["education_level", "marital_status", "housing_type", "employment_type", "income_kind", "segment"]:
        u[f"{col}_isna"] = u[col].isna().astype("int8")
        u[col] = u[col].astype("string").str.strip().str.lower().fillna("unknown")

    # Drop zero-variance *_isna flags for columns that had no nulls in raw data
    for col in ["employment_type", "income_kind", "segment"]:
        if u[f"{col}_isna"].sum() == 0:
            u.drop(columns=[f"{col}_isna"], inplace=True)

    # 4. Numeric missing indicators + non-destructive imputations
    u["income_isna"] = u["income_rub_year"].isna().astype("int8")
    u["children_isna"] = u["children_under18"].isna().astype("int8")
    u["has_car_isna"] = u["has_car"].isna().astype("int8")

    # Impute income by (segment, employment_type) median -> segment median -> global median
    grp_med = u.groupby(["segment", "employment_type"])["income_rub_year"].transform("median")
    seg_med = u.groupby("segment")["income_rub_year"].transform("median")
    u["income_rub_year_imp"] = (
        u["income_rub_year"]
        .fillna(grp_med)
        .fillna(seg_med)
        .fillna(u["income_rub_year"].median())
    )
    u["log_income"] = np.log1p(u["income_rub_year_imp"])

    # Impute children_under18 and has_car sensibly while keeping *_isna flags
    u["children_under18_imp"] = u["children_under18"].fillna(0.0).astype("int8")
    u["has_car_imp"] = u["has_car"].fillna(u["has_car"].mode().iloc[0]).astype("int8")

    # 5. Derived static financial & demographic features
    u["tenure_years_2025"] = (2025 - u["client_since_year"]).astype("int16")
    u["debt_to_income"] = (u["total_debt_rub"] / u["income_rub_year_imp"].clip(lower=1.0)).astype("float32")
    u["log_debt"] = np.log1p(u["total_debt_rub"]).astype("float32")
    u["has_debt"] = (u["total_debt_rub"] > 0).astype("int8")
    u["segment_ord"] = u["segment"].map({"mass": 0, "affluent": 1, "premium": 2}).astype("int8")
    u["education_ord"] = (
        u["education_level"]
        .map({"unknown": -1, "secondary": 0, "vocational": 1, "bachelor": 2, "master_plus": 3})
        .astype("int8")
    )
    u["is_pensioner"] = (u["employment_type"] == "pensioner").astype("int8")
    u["is_student"] = (u["employment_type"] == "student").astype("int8")
    u["is_self_employed"] = (u["employment_type"] == "self_employed").astype("int8")

    return u


def card_features_as_of(cards: pd.DataFrame, all_user_ids: np.ndarray, cutoff_ym: str) -> pd.DataFrame:
    """Compute point-in-time card features using ONLY cards opened on or before cutoff_ym."""
    c_sub = cards[cards["open_ym"] <= cutoff_ym].copy()
    cutoff_y, cutoff_m = map(int, cutoff_ym.split("-"))
    open_y = c_sub["open_ym"].str.slice(0, 4).astype(int)
    open_m = c_sub["open_ym"].str.slice(5, 7).astype(int)
    c_sub["card_age_months"] = (cutoff_y - open_y) * 12 + (cutoff_m - open_m)

    c_sub["is_debit"] = (c_sub["card_type"] == "Debit").astype("int8")
    c_sub["is_credit"] = (c_sub["card_type"] == "Credit").astype("int8")
    c_sub["is_prepaid"] = (c_sub["card_type"] == "Prepaid").astype("int8")
    agg = c_sub.groupby("user_id").agg(
        n_cards_active=("card_index", "count"),
        n_debit_cards=("is_debit", "sum"),
        n_credit_cards=("is_credit", "sum"),
        n_prepaid_cards=("is_prepaid", "sum"),
        total_credit_limit=("credit_limit_rub", "sum"),
        max_credit_limit=("credit_limit_rub", "max"),
        chip_card_share=("has_chip", "mean"),
        oldest_card_age_m=("card_age_months", "max"),
        newest_card_age_m=("card_age_months", "min"),
    ).reset_index()

    base = pd.DataFrame({"user_id": all_user_ids})
    out = base.merge(agg, on="user_id", how="left")
    zero_cols = [
        "n_cards_active", "n_debit_cards", "n_credit_cards", "n_prepaid_cards",
        "total_credit_limit", "max_credit_limit", "chip_card_share",
        "oldest_card_age_m", "newest_card_age_m",
    ]
    out[zero_cols] = out[zero_cols].fillna(0.0)
    out["has_credit_card"] = (out["n_credit_cards"] > 0).astype("int8")
    out["credit_card_share_cnt"] = (
        out["n_credit_cards"] / out["n_cards_active"].clip(lower=1.0)
    ).astype("float32")
    out["log_credit_limit"] = np.log1p(out["total_credit_limit"]).astype("float32")
    return out


def build_monthly_panel(
    tx: pd.DataFrame,
    cards: pd.DataFrame,
    offers: pd.DataFrame,
    all_user_ids: np.ndarray,
    eligible_cat_ids: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build:
      1. panel_monthly: lossless dense panel (1535 x 21 x 22) for eligible categories
      2. user_month_all: user x month summary across ALL 24 categories (for activity/recency/total spend)
      3. user_2024_all: user-level organic 2024 behavioral summary across ALL 24 categories
    """
    tx = tx.merge(cards[["user_id", "card_index", "card_type"]], on=["user_id", "card_index"], how="left")
    tx["month"] = tx["ts"].str.slice(0, 7)
    tx["month_index"] = tx["month"].map(MONTH_TO_IDX)
    tx = tx[tx["month_index"].notna()].copy()
    tx["month_index"] = tx["month_index"].astype("int8")
    tx["is_pos"] = tx["amount_rub"] > 0
    tx["is_neg"] = tx["amount_rub"] < 0
    tx["is_zero"] = tx["amount_rub"] == 0
    tx["has_error"] = tx["error"].notna()
    tx["is_online"] = tx["channel"] == "Online"
    tx["is_nfc"] = tx["channel"] == "NFC"
    tx["is_chip"] = tx["channel"] == "Chip"
    tx["is_credit"] = tx["card_type"] == "Credit"

    # Precompute component columns for single-pass fast groupby
    tx["pos_amt"] = np.where(tx["is_pos"], tx["amount_rub"], 0.0)
    tx["pos_clean_amt"] = np.where(tx["is_pos"] & (~tx["has_error"]), tx["amount_rub"], 0.0)
    tx["refund_amt"] = np.where(tx["is_neg"], -tx["amount_rub"], 0.0)
    tx["pos_online_amt"] = np.where(tx["is_pos"] & tx["is_online"], tx["amount_rub"], 0.0)
    tx["pos_nfc_amt"] = np.where(tx["is_pos"] & tx["is_nfc"], tx["amount_rub"], 0.0)
    tx["pos_chip_amt"] = np.where(tx["is_pos"] & tx["is_chip"], tx["amount_rub"], 0.0)
    tx["pos_credit_amt"] = np.where(tx["is_pos"] & tx["is_credit"], tx["amount_rub"], 0.0)
    tx["n_pos"] = tx["is_pos"].astype("int32")
    tx["n_pos_clean"] = (tx["is_pos"] & (~tx["has_error"])).astype("int32")
    tx["n_pos_err"] = (tx["is_pos"] & tx["has_error"]).astype("int32")
    tx["n_refund"] = tx["is_neg"].astype("int32")
    tx["n_zero"] = tx["is_zero"].astype("int32")

    # A. User x Month across ALL 24 categories (captures total activity & churn accurately)
    um_all = tx.groupby(["user_id", "month_index"], observed=True).agg(
        u_tot_spend_all=("pos_amt", "sum"),
        u_tot_refund_all=("refund_amt", "sum"),
        u_tot_tx_all=("n_pos", "sum"),
        u_tot_err_all=("n_pos_err", "sum"),
        u_online_amt=("pos_online_amt", "sum"),
        u_nfc_amt=("pos_nfc_amt", "sum"),
        u_chip_amt=("pos_chip_amt", "sum"),
        u_credit_amt=("pos_credit_amt", "sum"),
        u_n_cats_active=("category_id", "nunique"),
    ).reset_index()

    # B. User 2024 organic summary (ALL categories + eligible categories)
    tx24 = tx[tx["month_index"] <= 12]
    u24_all = tx24.groupby("user_id").agg(
        tot_spend_24_all=("pos_amt", "sum"),
        tot_spend_24_clean_all=("pos_clean_amt", "sum"),
        tot_refund_24_all=("refund_amt", "sum"),
        n_tx_24_all=("n_pos", "sum"),
        n_err_24_all=("n_pos_err", "sum"),
        n_active_months_24=("month_index", "nunique"),
        n_active_cats_24_all=("category_id", "nunique"),
        online_amt_24=("pos_online_amt", "sum"),
        nfc_amt_24=("pos_nfc_amt", "sum"),
        chip_amt_24=("pos_chip_amt", "sum"),
        credit_amt_24=("pos_credit_amt", "sum"),
    ).reset_index()

    # Eligible-category 2024 spend & HHI concentration
    tx24_el = tx24[tx24["category_id"].isin(eligible_cat_ids)]
    uc24_el = tx24_el.groupby(["user_id", "category_id"])["pos_amt"].sum().reset_index()
    u24_el_tot = uc24_el.groupby("user_id")["pos_amt"].sum().rename("tot_spend_24_elig")
    u24_el_ncats = uc24_el[uc24_el["pos_amt"] > 0].groupby("user_id")["category_id"].nunique().rename("n_active_cats_24_elig")
    uc24_el = uc24_el.merge(u24_el_tot, on="user_id")
    uc24_el["share_sq"] = (uc24_el["pos_amt"] / uc24_el["tot_spend_24_elig"].clip(lower=1e-9)) ** 2
    u24_hhi = uc24_el.groupby("user_id")["share_sq"].sum().rename("cat_hhi_24")

    u24 = pd.DataFrame({"user_id": all_user_ids})
    u24 = u24.merge(u24_all, on="user_id", how="left")
    u24 = u24.merge(u24_el_tot, on="user_id", how="left")
    u24 = u24.merge(u24_el_ncats, on="user_id", how="left")
    u24 = u24.merge(u24_hhi, on="user_id", how="left")
    u24 = u24.fillna(0.0)

    denom = u24["tot_spend_24_all"].clip(lower=1.0)
    u24["online_share_24"] = (u24["online_amt_24"] / denom).astype("float32")
    u24["nfc_share_24"] = (u24["nfc_amt_24"] / denom).astype("float32")
    u24["chip_share_24"] = (u24["chip_amt_24"] / denom).astype("float32")
    u24["credit_tx_share_24"] = (u24["credit_amt_24"] / denom).astype("float32")
    u24["refund_rate_24"] = (u24["tot_refund_24_all"] / denom).astype("float32")
    u24["err_rate_24"] = (u24["n_err_24_all"] / u24["n_tx_24_all"].clip(lower=1.0)).astype("float32")
    u24["elig_spend_share_24"] = (u24["tot_spend_24_elig"] / denom).astype("float32")
    u24.drop(columns=["online_amt_24", "nfc_amt_24", "chip_amt_24", "credit_amt_24"], inplace=True)

    # C. Dense monthly panel for eligible categories (1535 x 21 x 22)
    tx_el = tx[tx["category_id"].isin(eligible_cat_ids)]
    agg_ucm = tx_el.groupby(["user_id", "month_index", "category_id"], observed=True).agg(
        spend_pos_all=("pos_amt", "sum"),
        spend_pos_clean=("pos_clean_amt", "sum"),
        refund_rub=("refund_amt", "sum"),
        n_tx_pos=("n_pos", "sum"),
        n_tx_clean=("n_pos_clean", "sum"),
        n_tx_err=("n_pos_err", "sum"),
        n_tx_refund=("n_refund", "sum"),
        n_tx_zero=("n_zero", "sum"),
        cashback_rub=("cashback_rub", "sum"),
        online_amt=("pos_online_amt", "sum"),
        credit_amt=("pos_credit_amt", "sum"),
    ).reset_index()

    idx = pd.MultiIndex.from_product(
        [all_user_ids, range(1, 22), eligible_cat_ids],
        names=["user_id", "month_index", "category_id"],
    )
    panel = pd.DataFrame(index=idx).reset_index()
    panel["month"] = panel["month_index"].map({v: k for k, v in MONTH_TO_IDX.items()})
    panel = panel.merge(agg_ucm, on=["user_id", "month_index", "category_id"], how="left")

    fill_zero = [
        "spend_pos_all", "spend_pos_clean", "refund_rub",
        "n_tx_pos", "n_tx_clean", "n_tx_err", "n_tx_refund", "n_tx_zero",
        "cashback_rub", "online_amt", "credit_amt",
    ]
    panel[fill_zero] = panel[fill_zero].fillna(0.0)
    for c in ["n_tx_pos", "n_tx_clean", "n_tx_err", "n_tx_refund", "n_tx_zero"]:
        panel[c] = panel[c].astype("int32")

    panel["spend_net"] = panel["spend_pos_all"] - panel["refund_rub"]
    panel["avg_ticket"] = np.where(
        panel["n_tx_pos"] > 0, panel["spend_pos_all"] / panel["n_tx_pos"], 0.0
    )
    panel["online_spend_share"] = np.where(
        panel["spend_pos_all"] > 0, panel["online_amt"] / panel["spend_pos_all"], 0.0
    ).astype("float32")
    panel["credit_spend_share"] = np.where(
        panel["spend_pos_all"] > 0, panel["credit_amt"] / panel["spend_pos_all"], 0.0
    ).astype("float32")
    panel.drop(columns=["online_amt", "credit_amt"], inplace=True)

    # Merge offers_log (filter to modeled window & deduplicate after append)
    off = offers.copy()
    off["month_index"] = off["month"].map(MONTH_TO_IDX)
    off = off[off["month_index"].notna()].copy()
    off["month_index"] = off["month_index"].astype("int8")
    off = off.drop_duplicates(subset=["user_id", "month_index", "category_id"], keep="last")
    um_off_cnt = (
        off.groupby(["user_id", "month_index"])["category_id"]
        .count()
        .rename("n_offers_user_month")
        .reset_index()
    )
    panel = panel.merge(
        off[["user_id", "month_index", "category_id", "rate_pct"]],
        on=["user_id", "month_index", "category_id"],
        how="left",
    )
    panel["rate_pct"] = panel["rate_pct"].fillna(0).astype("int8")
    panel["is_treated"] = (panel["rate_pct"] > 0).astype("int8")
    panel = panel.merge(um_off_cnt, on=["user_id", "month_index"], how="left")
    panel["n_offers_user_month"] = panel["n_offers_user_month"].fillna(0).astype("int8")

    panel["has_spend_pos"] = (panel["spend_pos_all"] > 0).astype("int8")
    return panel, um_all, u24


def build_monthly_panel_from_preagg(
    preagg: pd.DataFrame,
    cards: pd.DataFrame,
    offers: pd.DataFrame,
    all_user_ids: np.ndarray,
    eligible_cat_ids: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build the exact same (panel, um_all, u24) from compact ClickHouse SQL aggregates
    grouped by (user_id, month, category_id, card_index) — zero raw transactions in RAM.
    """
    df = preagg.copy()
    df["month_index"] = df["month"].map(MONTH_TO_IDX)
    df = df[df["month_index"].notna()].copy()
    df["month_index"] = df["month_index"].astype("int8")
    df = df.merge(cards[["user_id", "card_index", "card_type"]], on=["user_id", "card_index"], how="left")
    df["pos_credit_amt"] = np.where(df["card_type"] == "Credit", df["pos_amt"], 0.0)

    # A. User x Month across ALL categories
    um_all = df.groupby(["user_id", "month_index"], observed=True).agg(
        u_tot_spend_all=("pos_amt", "sum"),
        u_tot_refund_all=("refund_amt", "sum"),
        u_tot_tx_all=("n_pos", "sum"),
        u_tot_err_all=("n_pos_err", "sum"),
        u_online_amt=("pos_online_amt", "sum"),
        u_nfc_amt=("pos_nfc_amt", "sum"),
        u_chip_amt=("pos_chip_amt", "sum"),
        u_credit_amt=("pos_credit_amt", "sum"),
        u_n_cats_active=("category_id", "nunique"),
    ).reset_index()

    # B. User 2024 organic summary
    df24 = df[df["month_index"] <= 12]
    u24_all = df24.groupby("user_id").agg(
        tot_spend_24_all=("pos_amt", "sum"),
        tot_spend_24_clean_all=("pos_clean_amt", "sum"),
        tot_refund_24_all=("refund_amt", "sum"),
        n_tx_24_all=("n_pos", "sum"),
        n_err_24_all=("n_pos_err", "sum"),
        n_active_months_24=("month_index", "nunique"),
        n_active_cats_24_all=("category_id", "nunique"),
        online_amt_24=("pos_online_amt", "sum"),
        nfc_amt_24=("pos_nfc_amt", "sum"),
        chip_amt_24=("pos_chip_amt", "sum"),
        credit_amt_24=("pos_credit_amt", "sum"),
    ).reset_index()

    df24_el = df24[df24["category_id"].isin(eligible_cat_ids)]
    uc24_el = df24_el.groupby(["user_id", "category_id"])["pos_amt"].sum().reset_index()
    u24_el_tot = uc24_el.groupby("user_id")["pos_amt"].sum().rename("tot_spend_24_elig")
    u24_el_ncats = uc24_el[uc24_el["pos_amt"] > 0].groupby("user_id")["category_id"].nunique().rename("n_active_cats_24_elig")
    uc24_el = uc24_el.merge(u24_el_tot, on="user_id")
    uc24_el["share_sq"] = (uc24_el["pos_amt"] / uc24_el["tot_spend_24_elig"].clip(lower=1e-9)) ** 2
    u24_hhi = uc24_el.groupby("user_id")["share_sq"].sum().rename("cat_hhi_24")

    u24 = pd.DataFrame({"user_id": all_user_ids})
    u24 = u24.merge(u24_all, on="user_id", how="left")
    u24 = u24.merge(u24_el_tot, on="user_id", how="left")
    u24 = u24.merge(u24_el_ncats, on="user_id", how="left")
    u24 = u24.merge(u24_hhi, on="user_id", how="left")
    u24 = u24.fillna(0.0)

    denom = u24["tot_spend_24_all"].clip(lower=1.0)
    u24["online_share_24"] = (u24["online_amt_24"] / denom).astype("float32")
    u24["nfc_share_24"] = (u24["nfc_amt_24"] / denom).astype("float32")
    u24["chip_share_24"] = (u24["chip_amt_24"] / denom).astype("float32")
    u24["credit_tx_share_24"] = (u24["credit_amt_24"] / denom).astype("float32")
    u24["refund_rate_24"] = (u24["tot_refund_24_all"] / denom).astype("float32")
    u24["err_rate_24"] = (u24["n_err_24_all"] / u24["n_tx_24_all"].clip(lower=1.0)).astype("float32")
    u24["elig_spend_share_24"] = (u24["tot_spend_24_elig"] / denom).astype("float32")
    u24.drop(columns=["online_amt_24", "nfc_amt_24", "chip_amt_24", "credit_amt_24"], inplace=True)

    # C. Dense monthly panel for eligible categories
    df_el = df[df["category_id"].isin(eligible_cat_ids)]
    agg_ucm = df_el.groupby(["user_id", "month_index", "category_id"], observed=True).agg(
        spend_pos_all=("pos_amt", "sum"),
        spend_pos_clean=("pos_clean_amt", "sum"),
        refund_rub=("refund_amt", "sum"),
        n_tx_pos=("n_pos", "sum"),
        n_tx_clean=("n_pos_clean", "sum"),
        n_tx_err=("n_pos_err", "sum"),
        n_tx_refund=("n_refund", "sum"),
        n_tx_zero=("n_zero", "sum"),
        cashback_rub=("cashback_rub", "sum"),
        online_amt=("pos_online_amt", "sum"),
        credit_amt=("pos_credit_amt", "sum"),
    ).reset_index()

    idx = pd.MultiIndex.from_product(
        [all_user_ids, range(1, 22), eligible_cat_ids],
        names=["user_id", "month_index", "category_id"],
    )
    panel = pd.DataFrame(index=idx).reset_index()
    panel["month"] = panel["month_index"].map({v: k for k, v in MONTH_TO_IDX.items()})
    panel = panel.merge(agg_ucm, on=["user_id", "month_index", "category_id"], how="left")

    fill_zero = [
        "spend_pos_all", "spend_pos_clean", "refund_rub",
        "n_tx_pos", "n_tx_clean", "n_tx_err", "n_tx_refund", "n_tx_zero",
        "cashback_rub", "online_amt", "credit_amt",
    ]
    panel[fill_zero] = panel[fill_zero].fillna(0.0)
    for c in ["n_tx_pos", "n_tx_clean", "n_tx_err", "n_tx_refund", "n_tx_zero"]:
        panel[c] = panel[c].astype("int32")

    panel["spend_net"] = panel["spend_pos_all"] - panel["refund_rub"]
    panel["avg_ticket"] = np.where(panel["n_tx_pos"] > 0, panel["spend_pos_all"] / panel["n_tx_pos"], 0.0)
    panel["online_spend_share"] = np.where(
        panel["spend_pos_all"] > 0, panel["online_amt"] / panel["spend_pos_all"], 0.0
    ).astype("float32")
    panel["credit_spend_share"] = np.where(
        panel["spend_pos_all"] > 0, panel["credit_amt"] / panel["spend_pos_all"], 0.0
    ).astype("float32")
    panel.drop(columns=["online_amt", "credit_amt"], inplace=True)

    off = offers.copy()
    off["month_index"] = off["month"].map(MONTH_TO_IDX)
    off = off[off["month_index"].notna()].copy()
    off["month_index"] = off["month_index"].astype("int8")
    off = off.drop_duplicates(subset=["user_id", "month_index", "category_id"], keep="last")
    um_off_cnt = (
        off.groupby(["user_id", "month_index"])["category_id"]
        .count()
        .rename("n_offers_user_month")
        .reset_index()
    )
    panel = panel.merge(
        off[["user_id", "month_index", "category_id", "rate_pct"]],
        on=["user_id", "month_index", "category_id"],
        how="left",
    )
    panel["rate_pct"] = panel["rate_pct"].fillna(0).astype("int8")
    panel["is_treated"] = (panel["rate_pct"] > 0).astype("int8")
    panel = panel.merge(um_off_cnt, on=["user_id", "month_index"], how="left")
    panel["n_offers_user_month"] = panel["n_offers_user_month"].fillna(0).astype("int8")
    panel["has_spend_pos"] = (panel["spend_pos_all"] > 0).astype("int8")
    return panel, um_all, u24


def build_point_in_time_snapshot(
    target_month_idx: int,
    target_month_str: str,
    panel: pd.DataFrame,
    um_all: pd.DataFrame,
    users_enriched: pd.DataFrame,
    cards: pd.DataFrame,
    cats_enriched: pd.DataFrame,
    s24_uc: pd.DataFrame,
    cal_month_seas: pd.DataFrame,
    is_inference: bool = False,
) -> pd.DataFrame:
    """
    Build strictly leak-free point-in-time feature matrix for target_month_idx
    using ONLY history from month_index < target_month_idx and cards open_ym < target_month_str.
    """
    hist = panel[panel["month_index"] < target_month_idx]
    hist_ctrl = hist[hist["is_treated"] == 0]
    hist_ctrl_25 = hist_ctrl[hist_ctrl["month_index"] >= 13]

    # 1. Expanding untreated (user, category) history strictly < target_month_idx
    hc_all = hist_ctrl.groupby(["user_id", "category_id"]).agg(
        hist_ctrl_months_all=("month_index", "count"),
        hist_ctrl_spend_mean=("spend_pos_all", "mean"),
        hist_ctrl_spend_std=("spend_pos_all", "std"),
        hist_ctrl_ntx_mean=("n_tx_pos", "mean"),
        hist_ctrl_pos_rate=("has_spend_pos", "mean"),
    ).reset_index()
    hc_all["hist_ctrl_spend_std"] = hc_all["hist_ctrl_spend_std"].fillna(0.0)

    # Expanding untreated 2025 history (< target_month_idx)
    if len(hist_ctrl_25) > 0:
        hc_25 = hist_ctrl_25.groupby(["user_id", "category_id"]).agg(
            hist_ctrl_months_25=("month_index", "count"),
            hist_ctrl_spend_25_mean=("spend_pos_all", "mean"),
            hist_ctrl_ntx_25_mean=("n_tx_pos", "mean"),
            hist_ctrl_pos_rate_25=("has_spend_pos", "mean"),
        ).reset_index()
    else:
        hc_25 = pd.DataFrame({
            "user_id": pd.Series(dtype="int32"),
            "category_id": pd.Series(dtype="int16"),
            "hist_ctrl_months_25": pd.Series(dtype="float64"),
            "hist_ctrl_spend_25_mean": pd.Series(dtype="float64"),
            "hist_ctrl_ntx_25_mean": pd.Series(dtype="float64"),
            "hist_ctrl_pos_rate_25": pd.Series(dtype="float64"),
        })

    # EWMA of untreated spend (half-life ~3 months, strictly < target_month_idx)
    hc_ewma_df = hist_ctrl[["user_id", "category_id", "month_index", "spend_pos_all"]].copy()
    age = (target_month_idx - 1) - hc_ewma_df["month_index"]
    hc_ewma_df["w"] = np.exp(-np.log(2.0) * age / 3.0)
    hc_ewma_df["ws"] = hc_ewma_df["w"] * hc_ewma_df["spend_pos_all"]
    hc_ewma = hc_ewma_df.groupby(["user_id", "category_id"]).agg(
        ws_sum=("ws", "sum"), w_sum=("w", "sum")
    ).reset_index()
    hc_ewma["hist_ewma3_ctrl_spend"] = hc_ewma["ws_sum"] / hc_ewma["w_sum"].clip(lower=1e-9)
    hc_ewma = hc_ewma[["user_id", "category_id", "hist_ewma3_ctrl_spend"]]

    # Recent activity in category over last 3 and 6 months (any treatment status, strictly < target)
    h_last3 = hist[hist["month_index"] >= target_month_idx - 3]
    h_last6 = hist[hist["month_index"] >= target_month_idx - 6]
    act3 = h_last3.groupby(["user_id", "category_id"]).agg(
        hist_cat_active_last3=("has_spend_pos", "sum"),
        hist_cat_spend_last3=("spend_pos_all", "mean"),
    ).reset_index()
    act6 = h_last6.groupby(["user_id", "category_id"]).agg(
        hist_cat_active_last6=("has_spend_pos", "sum"),
    ).reset_index()

    # Lag-1 untreated spend & lag-1 offer exposure
    h_lag1 = hist[hist["month_index"] == target_month_idx - 1][
        ["user_id", "category_id", "spend_pos_all", "rate_pct", "is_treated"]
    ].rename(
        columns={
            "spend_pos_all": "hist_spend_lag1_raw",
            "rate_pct": "hist_rate_lag1",
            "is_treated": "hist_was_treated_lag1",
        }
    )
    h_lag1["hist_spend_lag1_ctrl"] = np.where(
        h_lag1["hist_was_treated_lag1"] == 0, h_lag1["hist_spend_lag1_raw"], np.nan
    )
    h_lag1.drop(columns=["hist_spend_lag1_raw"], inplace=True)

    # Cumulative past offers in this (user, category) strictly < target_month_idx
    past_off = (
        hist.groupby(["user_id", "category_id"])["is_treated"]
        .sum()
        .rename("hist_n_past_offers_uc")
        .reset_index()
    )

    # 2. Point-in-time USER activity, recency, and trend (ALL 24 categories, strictly < target)
    um_hist = um_all[um_all["month_index"] < target_month_idx]
    um_last_active = (
        um_hist[um_hist["u_tot_tx_all"] > 0]
        .groupby("user_id")["month_index"]
        .agg(first_m="min", last_m="max", hist_user_active_months_all="count")
        .reset_index()
    )
    um_last_active["hist_user_recency_months"] = (target_month_idx - um_last_active["last_m"]).astype("float32")
    um_last_active["hist_user_months_since_first_tx"] = (target_month_idx - um_last_active["first_m"]).astype("float32")

    um_l3_df = um_hist[um_hist["month_index"] >= target_month_idx - 3].copy()
    um_l3_df["has_tx"] = (um_l3_df["u_tot_tx_all"] > 0).astype("int8")
    um_l3 = um_l3_df.groupby("user_id").agg(
        hist_user_spend_last3_sum=("u_tot_spend_all", "sum"),
        hist_user_tx_last3=("u_tot_tx_all", "sum"),
        hist_user_active_last3=("has_tx", "sum"),
    ).reset_index()
    um_l3["hist_user_spend_last3_mean"] = um_l3["hist_user_spend_last3_sum"] / 3.0
    um_l3.drop(columns=["hist_user_spend_last3_sum"], inplace=True)

    # User untreated 2025 trend vs 2024 (from eligible categories untreated months < target)
    if len(hist_ctrl_25) > 0:
        u_ctrl25 = (
            hist_ctrl_25.groupby(["user_id", "month_index"])["spend_pos_all"]
            .sum()
            .groupby("user_id")
            .mean()
            .rename("hist_user_elig_ctrl25_mo")
            .reset_index()
        )
    else:
        u_ctrl25 = pd.DataFrame({
            "user_id": pd.Series(dtype="int32"),
            "hist_user_elig_ctrl25_mo": pd.Series(dtype="float64"),
        })

    # 3. Point-in-time cards strictly opened BEFORE target month (prevents Q4 2025 card leak!)
    # Convert target_month_str to previous month cutoff
    ty, tm = map(int, target_month_str.split("-"))
    if tm == 1:
        prev_ym = f"{ty - 1}-12"
    else:
        prev_ym = f"{ty}-{tm - 1:02d}"
    all_uids = users_enriched["user_id"].to_numpy()
    pit_cards = card_features_as_of(cards, all_uids, cutoff_ym=prev_ym)

    # 4. Assemble target rows
    if not is_inference:
        base = panel[panel["month_index"] == target_month_idx][
            [
                "user_id", "month", "month_index", "category_id",
                "rate_pct", "is_treated", "n_offers_user_month",
                "spend_pos_all", "spend_pos_clean", "refund_rub",
                "n_tx_pos", "avg_ticket", "cashback_rub",
            ]
        ].rename(
            columns={
                "spend_pos_all": "target_spend",
                "spend_pos_clean": "target_spend_clean",
                "refund_rub": "target_refund",
                "n_tx_pos": "target_n_tx",
                "avg_ticket": "target_avg_ticket",
                "cashback_rub": "target_cashback",
            }
        )
    else:
        el_cats = sorted(cats_enriched["category_id"].unique().tolist())
        idx = pd.MultiIndex.from_product([all_uids, el_cats], names=["user_id", "category_id"])
        base = pd.DataFrame(index=idx).reset_index()
        base["month"] = target_month_str
        base["month_index"] = np.int8(target_month_idx)

    # Calendar features (deterministic)
    cal_m = int(target_month_str.split("-")[1])
    cal_y = int(target_month_str.split("-")[0])
    base["cal_month"] = np.int8(cal_m)
    base["days_in_month"] = np.int8(calendar.monthrange(cal_y, cal_m)[1]) if not is_inference else np.int8(31)

    # Join static 2024 user-category features
    df = base.merge(s24_uc, on=["user_id", "category_id"], how="left")
    # Join point-in-time expanding user-category history
    df = df.merge(hc_all, on=["user_id", "category_id"], how="left")
    df = df.merge(hc_25, on=["user_id", "category_id"], how="left")
    df = df.merge(hc_ewma, on=["user_id", "category_id"], how="left")
    df = df.merge(act3, on=["user_id", "category_id"], how="left")
    df = df.merge(act6, on=["user_id", "category_id"], how="left")
    df = df.merge(h_lag1, on=["user_id", "category_id"], how="left")
    df = df.merge(past_off, on=["user_id", "category_id"], how="left")

    # Fill missing 2025 expanding stats cleanly
    df["hist_ctrl_months_25"] = df["hist_ctrl_months_25"].fillna(0).astype("int8")
    df["hist_ctrl_spend_25_mean"] = df["hist_ctrl_spend_25_mean"].fillna(df["s24_mean"])
    df["hist_ctrl_ntx_25_mean"] = df["hist_ctrl_ntx_25_mean"].fillna(df["ntx24_mean"])
    df["hist_ctrl_pos_rate_25"] = df["hist_ctrl_pos_rate_25"].fillna(df["m24_active"] / 12.0)
    df["hist_cat_active_last3"] = df["hist_cat_active_last3"].fillna(0).astype("int8")
    df["hist_cat_active_last6"] = df["hist_cat_active_last6"].fillna(0).astype("int8")
    df["hist_cat_spend_last3"] = df["hist_cat_spend_last3"].fillna(0.0)
    df["hist_rate_lag1"] = df["hist_rate_lag1"].fillna(0).astype("int8")
    df["hist_was_treated_lag1"] = df["hist_was_treated_lag1"].fillna(0).astype("int8")
    df["hist_n_past_offers_uc"] = df["hist_n_past_offers_uc"].fillna(0).astype("int8")

    # Join point-in-time user activity & trend
    df = df.merge(
        um_last_active[["user_id", "hist_user_recency_months", "hist_user_months_since_first_tx", "hist_user_active_months_all"]],
        on="user_id",
        how="left",
    )
    df = df.merge(um_l3, on="user_id", how="left")
    df = df.merge(u_ctrl25, on="user_id", how="left")

    df["hist_user_has_any_tx"] = df["hist_user_active_months_all"].notna().astype("int8")
    df["hist_user_recency_months"] = df["hist_user_recency_months"].fillna(99.0).astype("float32")
    df["hist_user_months_since_first_tx"] = df["hist_user_months_since_first_tx"].fillna(0.0).astype("float32")
    df["hist_user_active_months_all"] = df["hist_user_active_months_all"].fillna(0).astype("int16")
    df["hist_user_spend_last3_mean"] = df["hist_user_spend_last3_mean"].fillna(0.0)
    df["hist_user_tx_last3"] = df["hist_user_tx_last3"].fillna(0).astype("int32")
    df["hist_user_active_last3"] = df["hist_user_active_last3"].fillna(0).astype("int8")
    df["hist_user_is_inactive_last3"] = (
        (df["hist_user_has_any_tx"] == 1) & (df["hist_user_active_last3"] == 0)
    ).astype("int8")

    # Join static user profile & point-in-time cards
    df = df.merge(users_enriched, on="user_id", how="left")
    df = df.merge(pit_cards, on="user_id", how="left")
    df["cards_gap_pit"] = (df["num_cards"] - df["n_cards_active"]).astype("int8")
    df["credit_util_proxy_pit"] = np.where(
        df["total_credit_limit"] > 0,
        df["total_debt_rub"] / df["total_credit_limit"],
        0.0,
    ).astype("float32")

    # Join category metadata & 2024 calendar seasonality
    df = df.merge(cats_enriched, on="category_id", how="left")
    if not is_inference:
        df = df.merge(
            cal_month_seas,
            left_on=["category_id", "cal_month"],
            right_on=["category_id", "cal_month"],
            how="left",
        )
    else:
        df["cat_cal_month_seas"] = df["cat_q4_seas"]

    # Empirical Bayes shrunk organic baseline (combines 2024 + untreated 2025, handles new 2025 users!)
    # Weight on 2025 untreated mean grows with observed untreated 2025 months: w25 = n25 / (n25 + 6)
    w25 = df["hist_ctrl_months_25"] / (df["hist_ctrl_months_25"] + 6.0)
    # For users with 0 spend in 2024 who became active in 2025, trust 2025 directly
    raw_base = np.where(
        (df["s24_mean"] == 0) & (df["hist_ctrl_months_25"] > 0),
        df["hist_ctrl_spend_25_mean"],
        (1.0 - w25) * df["s24_mean"] + w25 * df["hist_ctrl_spend_25_mean"],
    )
    # Apply deterministic 2024 calendar seasonality & zero-activity damping
    df["hist_shrunk_baseline"] = (raw_base * df["cat_cal_month_seas"]).astype("float64")
    df["log_s24_mean"] = np.log1p(df["s24_mean"]).astype("float32")
    df["log_hist_ctrl_spend"] = np.log1p(df["hist_ctrl_spend_mean"]).astype("float32")
    df["log_hist_shrunk_baseline"] = np.log1p(df["hist_shrunk_baseline"]).astype("float32")

    # User & category trends (strictly < target_month_idx)
    u24_elig_mo = df["tot_spend_24_elig"] / 12.0
    df["hist_user_elig_ctrl25_mo"] = df["hist_user_elig_ctrl25_mo"].fillna(u24_elig_mo)
    df["hist_user_trend_25_vs_24"] = (
        (df["hist_user_elig_ctrl25_mo"] + 100.0) / (u24_elig_mo + 100.0)
    ).clip(0.0, 5.0).astype("float32")
    df["hist_uc_trend_25_vs_24"] = (
        (df["hist_ctrl_spend_25_mean"] + 50.0) / (df["s24_mean"] + 50.0)
    ).clip(0.0, 5.0).astype("float32")

    # Treatment transforms & auxiliary targets for train/val
    if not is_inference:
        df["rate_sat5"] = df["rate_pct"].clip(upper=5).astype("int8")
        df["rate_log1p"] = np.log1p(df["rate_pct"]).astype("float32")
        df["target_spend_diff"] = df["target_spend"] - df["hist_shrunk_baseline"]
        df["target_log_ratio"] = np.log(
            (df["target_spend"] + 10.0) / (df["hist_shrunk_baseline"] + 10.0)
        ).astype("float32")
        # Realized net score proxy relative to shrunk baseline
        df["target_net_score_proxy"] = (
            df["m_c"] * df["target_spend_diff"] - 0.7 * df["target_cashback"]
        )

    return df


def main(preaggregated_tx: pd.DataFrame | None = None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading raw data from: {RAW_DIR}")

    users_raw = pd.read_csv(RAW_DIR / "users.csv", sep=";")
    cards_raw = pd.read_csv(RAW_DIR / "cards.csv", sep=";")
    cats_raw = pd.read_csv(RAW_DIR / "categories.csv", sep=";")
    offers_raw = pd.read_csv(RAW_DIR / "offers_log.csv", sep=";")
    rules = json.loads((RAW_DIR / "offer_rules.json").read_text(encoding="utf-8"))

    el_cats = cats_raw[cats_raw["eligible"] == 1].copy().reset_index(drop=True)
    eligible_cat_ids = sorted(el_cats["category_id"].tolist())
    all_user_ids = np.sort(users_raw["user_id"].unique())

    # 1. Clean users (no rows dropped!)
    users_clean = clean_users(users_raw)

    # 2. Build lossless monthly panel + 2024 organic user aggregates
    if preaggregated_tx is not None:
        print(
            f"Loaded: users={len(users_raw)}, cards={len(cards_raw)}, offers={len(offers_raw)}, "
            f"clickhouse_agg_rows={len(preaggregated_tx):,}"
        )
        print("Building lossless monthly panel from ClickHouse aggregates (zero raw tx in RAM)...")
        panel, um_all, u24 = build_monthly_panel_from_preagg(
            preaggregated_tx, cards_raw, offers_raw, all_user_ids, eligible_cat_ids
        )
        valid_months = set(ALL_MONTHS)
        t0_ref = preaggregated_tx[
            (preaggregated_tx["month"] < "2025-01")
            & (preaggregated_tx["month"].isin(valid_months))
            & (preaggregated_tx["user_id"].isin(all_user_ids))
            & (preaggregated_tx["category_id"].isin(eligible_cat_ids))
        ]
        s0_ref_sum = float(t0_ref["pos_amt"].sum() / 12.0)
        cb_ref_df = preaggregated_tx[
            (preaggregated_tx["month"].isin(valid_months))
            & (preaggregated_tx["user_id"].isin(all_user_ids))
            & (preaggregated_tx["category_id"].isin(eligible_cat_ids))
        ]
        cb_ref = float(cb_ref_df["cashback_rub"].sum())
    else:
        tx = pd.read_csv(
            RAW_DIR / "transactions.csv",
            sep=";",
            usecols=[
                "tx_id", "user_id", "card_index", "ts", "amount_rub",
                "cashback_rub", "channel", "mcc", "category_id", "error",
            ],
            dtype={
                "tx_id": "int64",
                "user_id": "int32",
                "card_index": "int8",
                "ts": "string",
                "amount_rub": "float64",
                "cashback_rub": "float64",
                "channel": "category",
                "mcc": "int32",
                "category_id": "int16",
                "error": "string",
            },
        )
        print(f"Loaded: users={len(users_raw)}, cards={len(cards_raw)}, offers={len(offers_raw)}, tx={len(tx):,}")
        print("Building lossless monthly panel...")
        panel, um_all, u24 = build_monthly_panel(tx, cards_raw, offers_raw, all_user_ids, eligible_cat_ids)
        tx_mo = tx["ts"].str.slice(0, 7)
        valid_months = set(ALL_MONTHS)
        t0_ref = tx[
            (tx["ts"] < "2025-01-01")
            & (tx_mo.isin(valid_months))
            & (tx["amount_rub"] > 0)
            & (tx["user_id"].isin(all_user_ids))
            & (tx["category_id"].isin(eligible_cat_ids))
        ]
        s0_ref_sum = float(t0_ref["amount_rub"].sum() / 12.0)
        cb_ref_df = tx[
            (tx_mo.isin(valid_months))
            & (tx["user_id"].isin(all_user_ids))
            & (tx["category_id"].isin(eligible_cat_ids))
        ]
        cb_ref = float(cb_ref_df["cashback_rub"].sum())

    # Enrich users with 2024 organic behavioral aggregates (ZERO 2025 leakage!)
    users_static_enriched = users_clean.merge(u24, on="user_id", how="left")
    users_static_enriched["sow_24"] = (
        users_static_enriched["tot_spend_24_all"] / users_static_enriched["income_rub_year_imp"].clip(lower=1.0)
    ).astype("float32")
    users_static_enriched["log_tot_spend_24"] = np.log1p(users_static_enriched["tot_spend_24_all"]).astype("float32")
    users_static_enriched["is_cold_start_24"] = (users_static_enriched["tot_spend_24_elig"] == 0).astype("int8")

    # 3. Exact 2024 user-category baseline features (for budget & modeling)
    p24 = panel[panel["month_index"] <= 12]
    s24_uc = p24.groupby(["user_id", "category_id"]).agg(
        s24_sum=("spend_pos_all", "sum"),
        s24_clean_sum=("spend_pos_clean", "sum"),
        s24_refund_sum=("refund_rub", "sum"),
        s24_std=("spend_pos_all", "std"),
        m24_active=("has_spend_pos", "sum"),
        ntx24_sum=("n_tx_pos", "sum"),
        online_share_24_uc=("online_spend_share", "mean"),
        credit_share_24_uc=("credit_spend_share", "mean"),
    ).reset_index()
    s24_uc["s24_mean"] = s24_uc["s24_sum"] / 12.0  # Exact match to check_submission.py s0!
    s24_uc["s24_clean_mean"] = s24_uc["s24_clean_sum"] / 12.0
    s24_uc["ntx24_mean"] = s24_uc["ntx24_sum"] / 12.0
    s24_uc["ticket24_mean"] = np.where(
        s24_uc["ntx24_sum"] > 0, s24_uc["s24_sum"] / s24_uc["ntx24_sum"], 0.0
    )
    s24_uc["has_s24"] = (s24_uc["s24_sum"] > 0).astype("int8")
    s24_uc["refund_rate_24_uc"] = np.where(
        s24_uc["s24_sum"] > 0, s24_uc["s24_refund_sum"] / s24_uc["s24_sum"], 0.0
    ).astype("float32")
    s24_uc = s24_uc.merge(u24[["user_id", "tot_spend_24_elig"]], on="user_id", how="left")
    s24_uc["cat_share_24"] = np.where(
        s24_uc["tot_spend_24_elig"] > 0,
        s24_uc["s24_sum"] / s24_uc["tot_spend_24_elig"],
        0.0,
    ).astype("float32")
    s24_uc.drop(columns=["s24_sum", "s24_clean_sum", "s24_refund_sum", "ntx24_sum", "tot_spend_24_elig"], inplace=True)

    # 4. Category seasonality from pure 2024 organic period (ZERO 2025 leakage!)
    c24_mo = p24.groupby(["category_id", "month_index"])["spend_pos_all"].sum().reset_index()
    c24_avg = c24_mo.groupby("category_id")["spend_pos_all"].mean().rename("c24_avg_mo")
    c24_mo = c24_mo.merge(c24_avg, on="category_id")
    c24_mo["cat_cal_month_seas"] = (c24_mo["spend_pos_all"] / c24_mo["c24_avg_mo"]).astype("float32")
    c24_mo["cal_month"] = c24_mo["month_index"].astype("int8")
    cal_month_seas = c24_mo[["category_id", "cal_month", "cat_cal_month_seas"]]

    c24_q4 = p24[p24["month_index"] >= 10].groupby("category_id")["spend_pos_all"].sum() / 3.0
    c24_all_mo = p24.groupby("category_id")["spend_pos_all"].sum() / 12.0
    cats_enriched = el_cats[["category_id", "slug", "name", "m_c", "r_max_pct"]].copy()
    cats_enriched["cat_q4_seas"] = (
        cats_enriched["category_id"].map(c24_q4) / cats_enriched["category_id"].map(c24_all_mo)
    ).astype("float32")
    cats_enriched["cat_24_monthly_total"] = cats_enriched["category_id"].map(c24_all_mo)
    cats_enriched["cat_24_active_user_share"] = (
        s24_uc.groupby("category_id")["has_s24"].mean().reindex(cats_enriched["category_id"]).to_numpy()
    ).astype("float32")

    # 5. Build leak-free expanding-window TRAIN (2025-01..2025-06), VAL (2025-07..2025-09), INFERENCE (Q4 2025)
    print("Building leak-free train_dataset (2025-01..2025-06)...")
    train_parts = [
        build_point_in_time_snapshot(
            MONTH_TO_IDX[m], m, panel, um_all, users_static_enriched,
            cards_raw, cats_enriched, s24_uc, cal_month_seas, is_inference=False
        )
        for m in TRAIN_MONTHS
    ]
    train_df = pd.concat(train_parts, ignore_index=True)

    print("Building leak-free val_dataset (2025-07..2025-09)...")
    val_parts = [
        build_point_in_time_snapshot(
            MONTH_TO_IDX[m], m, panel, um_all, users_static_enriched,
            cards_raw, cats_enriched, s24_uc, cal_month_seas, is_inference=False
        )
        for m in VAL_MONTHS
    ]
    val_df = pd.concat(val_parts, ignore_index=True)

    print("Building leak-free inference_q4_dataset (cutoff 2025-09, for Oct-Dec 2025)...")
    inf_df = build_point_in_time_snapshot(
        22, "2025-10", panel, um_all, users_static_enriched,
        cards_raw, cats_enriched, s24_uc, cal_month_seas, is_inference=True
    )

    # 6. Build full users_clean table (with cutoff 2025-09 cards & activity summary for EDA/dashboard)
    cards_2509 = card_features_as_of(cards_raw, all_user_ids, cutoff_ym="2025-09")
    um_act_2509 = (
        um_all[um_all["u_tot_tx_all"] > 0]
        .groupby("user_id")["month_index"]
        .agg(first_tx_month_idx="min", last_tx_month_idx="max", n_active_months_total="count")
        .reset_index()
    )
    users_final = users_static_enriched.merge(cards_2509, on="user_id", how="left")
    users_final = users_final.merge(um_act_2509, on="user_id", how="left")
    users_final["cards_gap_2509"] = (users_final["num_cards"] - users_final["n_cards_active"]).astype("int8")
    users_final["recency_months_2509"] = (22 - users_final["last_tx_month_idx"]).fillna(99).astype("int16")
    users_final["is_cold_start_full"] = users_final["last_tx_month_idx"].isna().astype("int8")
    users_final["is_inactive_q3_25"] = (
        (users_final["is_cold_start_full"] == 0) & (users_final["last_tx_month_idx"] < 19)
    ).astype("int8")

    # 7. Exact budget table matching check_submission.py
    budget_s0 = s24_uc[["user_id", "category_id", "s24_mean"]].rename(columns={"s24_mean": "s0_2024"})
    budget_s0 = budget_s0.merge(cats_enriched[["category_id", "slug", "name", "m_c", "r_max_pct", "cat_q4_seas"]], on="category_id", how="left")

    # --- INTEGRITY & ZERO-LEAKAGE ASSERTIONS ---
    # Check 1: Exact match to check_submission.py s0 formula
    s0_our_sum = float(budget_s0["s0_2024"].sum())
    assert abs(s0_ref_sum - s0_our_sum) < 1e-4, f"Budget s0 mismatch: ref={s0_ref_sum}, ours={s0_our_sum}"

    # Check 2: Cashback sum lossless
    cb_panel = float(panel["cashback_rub"].sum())
    assert abs(cb_ref - cb_panel) < 1e-3, f"Cashback mismatch: ref={cb_ref}, panel={cb_panel}"

    # Check 3: Exact row counts (zero rows dropped)
    n_u, n_c = len(all_user_ids), len(eligible_cat_ids)
    assert len(users_final) == n_u
    assert len(panel) == n_u * len(ALL_MONTHS) * n_c
    assert len(train_df) == n_u * len(TRAIN_MONTHS) * n_c
    assert len(val_df) == n_u * len(VAL_MONTHS) * n_c
    assert len(inf_df) == n_u * n_c

    # Check 4: Same feature columns across train, val, inference
    id_cols = ["user_id", "month", "month_index", "category_id"]
    treatment_cols = ["rate_pct", "is_treated", "n_offers_user_month", "rate_sat5", "rate_log1p"]
    target_cols = [
        "target_spend", "target_spend_clean", "target_refund",
        "target_n_tx", "target_avg_ticket", "target_cashback",
        "target_spend_diff", "target_log_ratio", "target_net_score_proxy",
    ]
    feature_cols = [c for c in inf_df.columns if c not in id_cols]
    assert set(feature_cols) == set(c for c in train_df.columns if c not in id_cols + treatment_cols + target_cols)
    assert set(feature_cols) == set(c for c in val_df.columns if c not in id_cols + treatment_cols + target_cols)

    # Check 5: No future card openings (> 2025-09) leaked
    assert cards_2509["n_cards_active"].sum() == (cards_raw["open_ym"] <= "2025-09").sum()

    # --- SAVE OUTPUTS ---
    print(f"Saving outputs to: {OUT_DIR}")
    users_final.to_parquet(OUT_DIR / "users_clean.parquet", index=False)
    users_final.to_csv(OUT_DIR / "users_clean.csv", sep=";", index=False)

    cats_enriched.to_parquet(OUT_DIR / "categories_clean.parquet", index=False)
    cats_enriched.to_csv(OUT_DIR / "categories_clean.csv", sep=";", index=False)

    budget_s0.to_parquet(OUT_DIR / "budget_s0_2024.parquet", index=False)
    budget_s0.to_csv(OUT_DIR / "budget_s0_2024.csv", sep=";", index=False)

    panel.to_parquet(OUT_DIR / "panel_monthly.parquet", index=False)
    train_df.to_parquet(OUT_DIR / "train_dataset.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val_dataset.parquet", index=False)
    inf_df.to_parquet(OUT_DIR / "inference_q4_dataset.parquet", index=False)

    cat_feature_cols = [
        c for c in feature_cols
        if str(train_df[c].dtype) in ("object", "string", "category")
    ]
    num_feature_cols = [c for c in feature_cols if c not in cat_feature_cols]

    metadata = {
        "n_users": int(len(users_final)),
        "n_eligible_categories": int(len(eligible_cat_ids)),
        "train_months": TRAIN_MONTHS,
        "val_months": VAL_MONTHS,
        "inference_cutoff": "2025-09",
        "rows": {
            "users_clean": int(len(users_final)),
            "categories_clean": int(len(cats_enriched)),
            "budget_s0_2024": int(len(budget_s0)),
            "panel_monthly": int(len(panel)),
            "train_dataset": int(len(train_df)),
            "val_dataset": int(len(val_df)),
            "inference_q4_dataset": int(len(inf_df)),
        },
        "budget": {
            "monthly_organic_s0_rub": round(s0_our_sum, 2),
            "quarterly_budget_025_rub": round(rules["budget_share_of_organic_spend"] * 3 * s0_our_sum, 2),
            "quarterly_budget_040_rub": round(0.004 * 3 * s0_our_sum, 2),
            "lambda_client_value_weight": rules["lambda_client_value_weight"],
            "cashback_cost_weight": round(1.0 - rules["lambda_client_value_weight"], 4),
        },
        "checksums": {
            "s0_2024_abs_diff_vs_check_submission": float(abs(s0_ref_sum - s0_our_sum)),
            "cashback_abs_diff_vs_raw_tx": float(abs(cb_ref - cb_panel)),
            "future_cards_excluded_after_2025_09": int((cards_raw["open_ym"] > "2025-09").sum()),
            "train_treated_rows": int(train_df["is_treated"].sum()),
            "val_treated_rows": int(val_df["is_treated"].sum()),
        },
        "columns": {
            "id_cols": id_cols,
            "treatment_cols": treatment_cols,
            "target_cols": target_cols,
            "feature_cols": feature_cols,
            "num_feature_cols": num_feature_cols,
            "cat_feature_cols": cat_feature_cols,
        },
    }
    (OUT_DIR / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== BUILD COMPLETE & ALL ASSERTIONS PASSED ===")
    print(json.dumps(metadata["rows"], indent=2))
    print("Budget:", json.dumps(metadata["budget"], indent=2))
    print("Checksums:", json.dumps(metadata["checksums"], indent=2))
    print(f"Total features: {len(feature_cols)} (numeric={len(num_feature_cols)}, categorical={len(cat_feature_cols)})")


if __name__ == "__main__":
    main()
