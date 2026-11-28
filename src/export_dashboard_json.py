"""Export validated ML outputs into a single typed JSON bundle for the React+TS dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "final_data"
OUT_DIR = ROOT / "outputs"
WEB_DATA_PATH = ROOT / "dashboard-web" / "public" / "data" / "dashboard_data.json"


def compute_category_correlations(data_dir: Path, cats: pd.DataFrame) -> dict | None:
    """Compute 22x22 Spearman correlation matrix of client category spend."""
    panel_path = data_dir / "panel_monthly.parquet"
    if not panel_path.exists():
        return None
    panel = pd.read_parquet(panel_path, columns=["user_id", "category_id", "spend_pos_all"])
    uc = panel.groupby(["user_id", "category_id"])["spend_pos_all"].sum().unstack(fill_value=0)
    ordered_ids = [int(cid) for cid in cats.sort_values("m_c", ascending=False)["category_id"].tolist() if int(cid) in uc.columns]
    uc = uc[ordered_ids]
    corr = uc.corr(method="spearman").fillna(0.0).round(3)
    return {
        "category_ids": ordered_ids,
        "matrix": corr.values.tolist(),
    }


def main() -> None:
    WEB_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    meta = json.loads((DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    report = json.loads((OUT_DIR / "metrics_report.json").read_text(encoding="utf-8"))
    seg_summary = pd.read_csv(OUT_DIR / "segment_summary.csv", sep=";")
    seg_offers = pd.read_csv(OUT_DIR / "segment_offers.csv", sep=";")
    seg_rates = pd.read_csv(OUT_DIR / "segment_category_rates.csv", sep=";")
    cats = pd.read_parquet(DATA_DIR / "categories_clean.parquet")
    imp = pd.read_csv(OUT_DIR / "uplift_feature_importance.csv")
    users = pd.read_parquet(OUT_DIR / "user_segments.parquet")

    # Compact user age/income histogram bins per segment for lightweight frontend payload
    user_points = users[
        ["user_id", "segment_id", "age_at_window_end", "income_rub_year_imp", "is_salary_client", "pred_elast_2pct"]
    ].copy()
    user_points["income_k"] = (user_points["income_rub_year_imp"] / 1000.0).round(1)
    user_points["elast_pct"] = (user_points["pred_elast_2pct"] * 100.0).round(1)

    bundle = {
        "budget_limit_rub": float(meta["budget"]["quarterly_budget_025_rub"]),
        "lambda_client": float(meta["budget"]["lambda_client_value_weight"]),
        "n_total_users": int(meta["n_users"]),
        "categories": cats.sort_values("m_c", ascending=False).to_dict(orient="records"),
        "segments": seg_summary.to_dict(orient="records"),
        "offers": seg_offers.to_dict(orient="records"),
        "rates": seg_rates.to_dict(orient="records"),
        "feature_importance": imp.head(15).to_dict(orient="records"),
        "stacking_weights": report["stacking_full_weights"],
        "policy_val_comparison": [
            {"strategy": k, **v} for k, v in report["policy_val_comparison"].items()
        ],
        "k_sweep": report["segmentation_justification_k_sweep"],
        "users_compact": user_points[
            ["user_id", "segment_id", "age_at_window_end", "income_k", "is_salary_client", "elast_pct"]
        ].to_dict(orient="records"),
        "category_correlations": compute_category_correlations(DATA_DIR, cats),
    }

    WEB_DATA_PATH.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {WEB_DATA_PATH} ({WEB_DATA_PATH.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
