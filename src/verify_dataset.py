"""Integrity and zero-leakage verification suite for final_data/."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "final_data"
RAW_DIR = Path(__file__).resolve().parent.parent / "hackathon_cashback"


def main() -> None:
    meta = json.loads((DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    users = pd.read_parquet(DATA_DIR / "users_clean.parquet")
    cats = pd.read_parquet(DATA_DIR / "categories_clean.parquet")
    s0 = pd.read_parquet(DATA_DIR / "budget_s0_2024.parquet")
    panel = pd.read_parquet(DATA_DIR / "panel_monthly.parquet")
    train = pd.read_parquet(DATA_DIR / "train_dataset.parquet")
    val = pd.read_parquet(DATA_DIR / "val_dataset.parquet")
    inf = pd.read_parquet(DATA_DIR / "inference_q4_dataset.parquet")
    offers = pd.read_csv(RAW_DIR / "offers_log.csv", sep=";")

    print("=== 1. SHAPE & COMPLETENESS CHECK ===")
    for name, df in [("users", users), ("cats", cats), ("s0", s0), ("panel", panel), ("train", train), ("val", val), ("inf", inf)]:
        print(f"  {name:8s}: {df.shape}")

    # Exact offer conservation
    assert int(train["is_treated"].sum() + val["is_treated"].sum()) == len(offers), "Offers count mismatch!"
    assert int(panel["is_treated"].sum()) == len(offers), "Panel offers count mismatch!"
    print(f"  Offers conserved: train={int(train['is_treated'].sum())} + val={int(val['is_treated'].sum())} == {len(offers)}")

    print("\n=== 2. ZERO-LEAKAGE POINT-IN-TIME CHECKS ===")
    assert train.loc[train["month"] == "2025-01", "hist_ctrl_months_25"].max() == 0
    assert train.loc[train["month"] == "2025-06", "hist_ctrl_months_25"].max() <= 5
    assert val.loc[val["month"] == "2025-07", "hist_ctrl_months_25"].max() <= 6
    assert val.loc[val["month"] == "2025-09", "hist_ctrl_months_25"].max() <= 8
    assert inf["hist_ctrl_months_25"].max() <= 9
    # Verify future Q4 cards excluded everywhere
    assert train["n_cards_active"].max() <= 9
    assert val["n_cards_active"].max() <= 9
    print("  All temporal expanding-window & card-cutoff bounds PASSED!")

    print("\n=== 3. CLEANING & COLD-START / CHURN PRESERVATION ===")
    assert set(users["gender"].unique()) == {"Female", "Male"}
    assert users["home_city"].nunique() == 44
    assert 199 in set(users["user_id"])
    assert 199 in set(inf["user_id"])
    assert int(users.loc[users["user_id"] == 199, "is_cold_start_full"].iloc[0]) == 1
    assert float(s0.loc[s0["user_id"] == 199, "s0_2024"].sum()) == 0.0
    print(f"  Clean genders: {sorted(users['gender'].unique())}")
    print(f"  Clean cities: {users['home_city'].nunique()} (down from 58 dirty strings)")
    print(f"  Cold-start 2024 users: {int(users['is_cold_start_24'].sum())} | Full cold-start: {int(users['is_cold_start_full'].sum())} | Inactive Q3 2025: {int(users['is_inactive_q3_25'].sum())}")

    print("\n=== 4. NULL AUDIT ON ML FEATURE COLUMNS ===")
    feat_cols = meta["columns"]["feature_cols"]
    for name, df in [("train", train), ("val", val), ("inf", inf)]:
        nulls = df[feat_cols].isna().sum()
        nulls = nulls[nulls > 0].to_dict()
        print(f"  {name} nulls in feature_cols: {nulls}")

    print("\n=== 5. SANITY CHECK: SHRUNK BASELINE QUALITY ON UNTREATED VAL (2025-07..09) ===")
    vc = val[val["is_treated"] == 0]
    mae_s24 = float((vc["target_spend"] - vc["s24_mean"]).abs().mean())
    mae_shrunk = float((vc["target_spend"] - vc["hist_shrunk_baseline"]).abs().mean())
    ratio_shrunk = float(vc["target_spend"].sum() / vc["hist_shrunk_baseline"].sum())
    print(f"  Untreated VAL MAE (raw s24_mean):           {mae_s24:.2f} RUB")
    print(f"  Untreated VAL MAE (hist_shrunk_baseline):   {mae_shrunk:.2f} RUB")
    print(f"  Untreated VAL total spend / shrunk_base:    {ratio_shrunk:.4f}")

    # File sizes
    print("\n=== 6. SAVED FILES IN final_data/ ===")
    for p in sorted(DATA_DIR.iterdir()):
        print(f"  {p.name:32s} {p.stat().st_size / 1e6:7.2f} MB")
    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
