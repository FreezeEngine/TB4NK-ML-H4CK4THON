"""
Retraining orchestrator reusing the existing `src/` dataset builder & ML pipeline.

Two execution paths:
  1. Fast re-optimization (~2s): triggered when this version only updated `categories`
     or `offer_rules`, its parent version has trained `q4_value_cost.parquet`, and all
     eligible categories / rates exist in the cached value-cost table.
     Recomputes V_mean / V_se / C_bud and re-solves exact MILP (`solve_segment_milp`)
     without retraining GBDT models.
  2. Full dataset rebuild + ML retraining: triggered when `users`, `cards`, `offers_log`,
     or `transactions` changed (or when a newly enabled category requires fresh ML features).
     - Streams transactions into ClickHouse (if USE_CLICKHOUSE=true and reachable) and
       executes SQL monthly aggregation inside ClickHouse C++ engine so Python NEVER
       loads raw `transactions.csv` into Pandas RAM (supports 3M -> 30M -> 3B rows).
     - Falls back cleanly to local Pandas reading if ClickHouse is disabled/unreachable.
     - Rebuilds leak-free `final_data` via `src/build_dataset.py`.
     - Retrains `BaselineSpendModel` + uplift ensemble (`fast`: GLM+LGBM; `full`: 3-fold
       4-family `BaggedStackingUplift`) -> `segment_two_level_hybrid` -> `solve_segment_milp`.
     - Exports `submission.csv`, `outputs/*`, and RFC-strict `dashboard_data.json` into the
       version directory and activates the version for the dashboard.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from backend.config import (
    BASE_FINAL_DATA_DIR,
    BASE_OUTPUTS_DIR,
    BASE_RAW_DIR,
    DASHBOARD_PUBLIC_JSON,
    ROOT_DIR,
    STORAGE_DIR,
    USE_CLICKHOUSE,
    VERSIONS_DIR,
)
from backend.storage import atomic_copy_file, get_version, update_job, update_version
from backend.validators import ALLOWED_FILE_TYPES

# Ensure `src/` modules (`models`, `optimizer`, `segmentation`, `build_dataset`) are importable
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _sanitize_json_obj(obj):
    """Recursively replace NaN/Inf floats and numpy scalars so RFC 8259 JSON never breaks."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    return obj


def _resolve_parent_artifact_dirs(version: dict) -> tuple[Path, Path] | None:
    """Locate (final_data_dir, outputs_dir) of the parent version (or baseline)."""
    parent_id = version.get("parent_version_id")
    if not parent_id or parent_id == "v1_baseline":
        if (
            (BASE_OUTPUTS_DIR / "q4_value_cost.parquet").exists()
            and (BASE_FINAL_DATA_DIR / "dataset_metadata.json").exists()
        ):
            return BASE_FINAL_DATA_DIR, BASE_OUTPUTS_DIR
        return None

    p_dir = VERSIONS_DIR / parent_id
    p_data = p_dir / "final_data"
    p_out = p_dir / "outputs"
    if (p_out / "q4_value_cost.parquet").exists() and (p_data / "dataset_metadata.json").exists():
        return p_data, p_out
    return None


def _resolve_override_path(override_entry: dict) -> Path:
    return STORAGE_DIR / override_entry["path"]


def _is_fast_reopt_only(version: dict) -> bool:
    """
    Return True if this version only modified config/rule files (`categories`, `offer_rules`),
    its parent has cached `q4_value_cost.parquet`, AND no newly-enabled categories were added
    outside the parent's cached category set.
    """
    updated = version.get("updated_files", [])
    if updated and not all(ALLOWED_FILE_TYPES[ft]["fast_reopt_only"] for ft in updated):
        return False

    parent_dirs = _resolve_parent_artifact_dirs(version)
    if parent_dirs is None:
        return False

    overrides = version.get("file_overrides", {})
    if "categories" in overrides:
        parent_data_dir, _ = parent_dirs
        cats_base = pd.read_parquet(parent_data_dir / "categories_clean.parquet")
        base_cat_ids = set(cats_base["category_id"].astype(int).tolist())
        cats_new = pd.read_csv(_resolve_override_path(overrides["categories"]), sep=";")
        new_elig_ids = set(cats_new[cats_new["eligible"] == 1]["category_id"].astype(int).tolist())
        # If new eligible categories were introduced that don't exist in cached vc_base, do full retrain
        if not new_elig_ids.issubset(base_cat_ids):
            return False

    return True


def _build_dashboard_bundle(
    data_dir: Path,
    out_dir: Path,
    target_json_path: Path,
) -> dict:
    """Build RFC-strict dashboard_data.json matching `src/export_dashboard_json.py`."""
    meta = json.loads((data_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    report = json.loads((out_dir / "metrics_report.json").read_text(encoding="utf-8"))
    seg_summary = pd.read_csv(out_dir / "segment_summary.csv", sep=";")
    seg_offers = pd.read_csv(out_dir / "segment_offers.csv", sep=";")
    seg_rates = pd.read_csv(out_dir / "segment_category_rates.csv", sep=";")
    cats = pd.read_parquet(data_dir / "categories_clean.parquet")
    imp_path = out_dir / "uplift_feature_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path)
    else:
        imp = pd.DataFrame(columns=["feature", "importance_gain"])
    users = pd.read_parquet(out_dir / "user_segments.parquet")

    user_points = users[
        ["user_id", "segment_id", "age_at_window_end", "income_rub_year_imp", "is_salary_client", "pred_elast_2pct"]
    ].copy()
    user_points["income_k"] = (user_points["income_rub_year_imp"] / 1000.0).round(1)
    user_points["elast_pct"] = (user_points["pred_elast_2pct"] * 100.0).round(1)

    panel_path = data_dir / "panel_monthly.parquet"
    if not panel_path.exists():
        panel_path = BASE_FINAL_DATA_DIR / "panel_monthly.parquet"
    cat_correlations = None
    if panel_path.exists():
        panel = pd.read_parquet(panel_path, columns=["user_id", "category_id", "spend_pos_all"])
        uc = panel.groupby(["user_id", "category_id"])["spend_pos_all"].sum().unstack(fill_value=0)
        ordered_ids = [int(cid) for cid in cats.sort_values("m_c", ascending=False)["category_id"].tolist() if int(cid) in uc.columns]
        if ordered_ids:
            corr = uc[ordered_ids].corr(method="spearman").fillna(0.0).round(3)
            cat_correlations = {"category_ids": ordered_ids, "matrix": corr.values.tolist()}

    raw_bundle = {
        "budget_limit_rub": float(meta["budget"]["quarterly_budget_025_rub"]),
        "lambda_client": float(meta["budget"]["lambda_client_value_weight"]),
        "n_total_users": int(meta["n_users"]),
        "categories": cats.sort_values("m_c", ascending=False).to_dict(orient="records"),
        "segments": seg_summary.to_dict(orient="records"),
        "offers": seg_offers.to_dict(orient="records"),
        "rates": seg_rates.to_dict(orient="records"),
        "feature_importance": imp.head(15).to_dict(orient="records"),
        "stacking_weights": report.get("stacking_full_weights", {}),
        "policy_val_comparison": [
            {"strategy": k, **v} for k, v in report.get("policy_val_comparison", {}).items()
        ],
        "k_sweep": report.get("segmentation_justification_k_sweep", []),
        "users_compact": user_points[
            ["user_id", "segment_id", "age_at_window_end", "income_k", "is_salary_client", "elast_pct"]
        ].to_dict(orient="records"),
        "category_correlations": cat_correlations,
    }
    bundle = _sanitize_json_obj(raw_bundle)

    target_json_path.parent.mkdir(parents=True, exist_ok=True)
    target_json_path.write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return bundle


def _extract_version_metrics(milp_info: dict, lambda_client: float = 0.3) -> dict:
    sc = float(milp_info.get("expected_score_rub", 0.0))
    cb = float(milp_info.get("expected_cashback_rub", 0.0))
    direct_pnl = sc - lambda_client * cb
    return {
        "expected_score_rub": round(sc, 2),
        "direct_pnl_rub": round(direct_pnl, 2),
        "expected_delta_spend_rub": round(float(milp_info.get("expected_delta_spend_rub", 0.0)), 2),
        "expected_cashback_rub": round(cb, 2),
        "budget_used_rub": round(float(milp_info.get("budget_used_rub", 0.0)), 2),
        "budget_util_pct": round(float(milp_info.get("budget_util_pct", 0.0)), 2),
        "n_client_offers": int(milp_info.get("n_client_offers", 0)),
        "n_clients_covered": int(milp_info.get("n_clients_covered", 0)),
    }


def _export_segment_outputs(
    vc_q4: pd.DataFrame,
    q4_user_segs: pd.DataFrame,
    q4_u_table: pd.DataFrame,
    q4_seg_offers: pd.DataFrame,
    q4_sub_df: pd.DataFrame,
    cats_df: pd.DataFrame,
    out_dir: Path,
    sub_path: Path,
) -> pd.DataFrame:
    from segmentation import name_behavioral_segments

    out_dir.mkdir(parents=True, exist_ok=True)
    seg_summary_df = name_behavioral_segments(q4_u_table, q4_user_segs, q4_seg_offers, cats_df)

    q4_sub_df.to_csv(sub_path, sep=";", index=False)

    q4_user_segs_full = (
        q4_user_segs
        .merge(seg_summary_df[["segment_id", "segment_name"]], on="segment_id", how="left")
        .merge(q4_u_table, on="user_id", how="left")
    )
    q4_user_segs_full.to_parquet(out_dir / "user_segments.parquet", index=False)
    q4_user_segs_full.to_csv(out_dir / "user_segments.csv", sep=";", index=False)

    q4_seg_offers_named = (
        q4_seg_offers
        .merge(seg_summary_df[["segment_id", "segment_name"]], on="segment_id", how="left")
        .merge(cats_df[["category_id", "slug", "name", "m_c", "r_max_pct"]], on="category_id", how="left")
    )
    q4_seg_offers_named.to_csv(out_dir / "segment_offers.csv", sep=";", index=False)
    seg_summary_df.to_csv(out_dir / "segment_summary.csv", sep=";", index=False)
    vc_q4.to_parquet(out_dir / "q4_value_cost.parquet", index=False)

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
    scr.to_csv(out_dir / "segment_category_rates.csv", sep=";", index=False)
    return seg_summary_df


def _run_fast_reopt(
    version: dict,
    v_dir: Path,
    progress_cb: Callable[[str, int], None],
) -> dict:
    """Re-solve MILP in ~2 seconds when only categories.csv or offer_rules.json changed."""
    from optimizer import solve_segment_milp

    progress_cb("Загрузка прогнозов ML родительской версии и новых правил", 20)
    parent_dirs = _resolve_parent_artifact_dirs(version)
    if parent_dirs is None:
        raise FileNotFoundError("Не найдены обученные артефакты родительской версии для быстрого пересчёта.")
    parent_data_dir, parent_out_dir = parent_dirs

    overrides = version.get("file_overrides", {})
    data_dir = v_dir / "final_data"
    out_dir = v_dir / "outputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((parent_data_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    report = json.loads((parent_out_dir / "metrics_report.json").read_text(encoding="utf-8"))
    cats_base = pd.read_parquet(parent_data_dir / "categories_clean.parquet")
    vc_base = pd.read_parquet(parent_out_dir / "q4_value_cost.parquet")
    users_full_base = pd.read_parquet(parent_out_dir / "user_segments.parquet")

    # Apply categories.csv override first so budget_s0 reflects active eligible categories
    if "categories" in overrides:
        cats_new_raw = pd.read_csv(_resolve_override_path(overrides["categories"]), sep=";")
        cats_el = cats_new_raw[cats_new_raw["eligible"] == 1][
            ["category_id", "slug", "name", "m_c", "r_max_pct"]
        ].copy()
        extra_cols = [c for c in cats_base.columns if c not in {"slug", "name", "m_c", "r_max_pct"}]
        cats_df = cats_el.merge(cats_base[extra_cols], on="category_id", how="left")
        for c in ["cat_q4_seas", "cat_24_monthly_total", "cat_24_active_user_share"]:
            if c in cats_df.columns:
                cats_df[c] = cats_df[c].fillna(1.0 if c == "cat_q4_seas" else 0.0)
    else:
        cats_df = cats_base.copy()

    # Recompute exact 2024 organic monthly base over remaining eligible categories if budget table exists
    elig_cat_ids = set(cats_df["category_id"].astype(int).tolist())
    s0_path = parent_data_dir / "budget_s0_2024.parquet"
    if not s0_path.exists():
        s0_path = BASE_FINAL_DATA_DIR / "budget_s0_2024.parquet"
    if s0_path.exists():
        s0_df = pd.read_parquet(s0_path)
        s0_filtered = s0_df[s0_df["category_id"].isin(elig_cat_ids)]
        monthly_s0 = float(s0_filtered["s0_2024"].sum())
        s0_filtered.to_parquet(data_dir / "budget_s0_2024.parquet", index=False)
    else:
        monthly_s0 = float(meta["budget"]["monthly_organic_s0_rub"])

    # Apply offer_rules.json override if present
    rules_path = (
        _resolve_override_path(overrides["offer_rules"])
        if "offer_rules" in overrides
        else BASE_RAW_DIR / "offer_rules.json"
    )
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    lambda_client = float(rules["lambda_client_value_weight"])
    cb_weight = 1.0 - lambda_client
    max_cats = int(rules["max_categories_per_client_month"])
    rate_grid = [int(r) for r in rules["rate_grid_pct"]]
    budget_limit = float(rules["budget_share_of_organic_spend"]) * 3.0 * monthly_s0

    meta["n_eligible_categories"] = int(len(cats_df))
    meta["budget"]["monthly_organic_s0_rub"] = round(monthly_s0, 2)
    meta["budget"]["quarterly_budget_025_rub"] = round(budget_limit, 2)
    meta["budget"]["lambda_client_value_weight"] = lambda_client
    meta["budget"]["cashback_cost_weight"] = round(cb_weight, 4)

    cats_df.to_parquet(data_dir / "categories_clean.parquet", index=False)
    (data_dir / "dataset_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    progress_cb("Пересчёт экономики ставок (m_c, r_max, λ, бюджет)", 50)
    vc = vc_base.merge(cats_df[["category_id", "m_c", "r_max_pct"]], on="category_id", how="inner")
    vc = vc[(vc["rate_pct"] <= vc["r_max_pct"]) & (vc["rate_pct"].isin(rate_grid))].copy()
    if len(vc) == 0:
        raise ValueError(
            "После применения новых правил/категорий не осталось доступных пар (категория, ставка). "
            "Проверьте eligible, r_max_pct и rate_grid_pct."
        )

    r_frac = vc["rate_pct"].to_numpy(dtype=np.float64) / 100.0
    m_c = vc["m_c"].to_numpy(dtype=np.float64)
    mu0 = vc["mu0_monthly"].to_numpy(dtype=np.float64)
    u_se = vc["u_se"].to_numpy(dtype=np.float64)
    delta_s = vc["delta_spend"].to_numpy(dtype=np.float64)
    exp_cb = vc["expected_cb"].to_numpy(dtype=np.float64)

    vc["V_mean"] = m_c * delta_s - cb_weight * exp_cb
    vc["V_se"] = np.abs(3.0 * mu0 * (m_c - cb_weight * r_frac)) * u_se
    vc = vc.drop(columns=["m_c", "r_max_pct"]).reset_index(drop=True)

    progress_cb("Запуск точного MILP-оптимизатора по сегментам", 75)
    robust_alpha = float(report.get("selected_hyperparams", {}).get("robust_alpha", 0.5))
    q4_user_segs = users_full_base[["user_id", "segment_id"]].copy()
    q4_u_table = users_full_base.drop(
        columns=[c for c in ["segment_id", "segment_name"] if c in users_full_base.columns]
    )

    q4_seg_offers, q4_sub_df, q4_milp_info = solve_segment_milp(
        vc, q4_user_segs, budget=budget_limit, max_cats=max_cats, robust_alpha=robust_alpha
    )

    progress_cb("Экспорт submission.csv и данных дашборда", 90)
    _export_segment_outputs(
        vc_q4=vc,
        q4_user_segs=q4_user_segs,
        q4_u_table=q4_u_table,
        q4_seg_offers=q4_seg_offers,
        q4_sub_df=q4_sub_df,
        cats_df=cats_df,
        out_dir=out_dir,
        sub_path=v_dir / "submission.csv",
    )

    imp_src = parent_out_dir / "uplift_feature_importance.csv"
    if not imp_src.exists():
        imp_src = BASE_OUTPUTS_DIR / "uplift_feature_importance.csv"
    if imp_src.exists():
        shutil.copy2(imp_src, out_dir / "uplift_feature_importance.csv")
    else:
        pd.DataFrame(columns=["feature", "importance_gain"]).to_csv(
            out_dir / "uplift_feature_importance.csv", index=False
        )

    report["q4_final_segment_milp"] = q4_milp_info
    report["retrain_mode"] = "fast_reopt"
    (out_dir / "metrics_report.json").write_text(
        json.dumps(_sanitize_json_obj(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    shutil.copy2(out_dir / "metrics_report.json", v_dir / "metrics_report.json")

    _build_dashboard_bundle(data_dir, out_dir, v_dir / "dashboard_data.json")
    return _extract_version_metrics(q4_milp_info, lambda_client=lambda_client)


def _append_csv_stream(dst_file: Path, src_csv: Path) -> None:
    """Append src_csv (skipping its header) to dst_file in 1 MB chunks, ensuring newline safety."""
    need_nl = False
    if dst_file.exists() and dst_file.stat().st_size > 0:
        with dst_file.open("rb") as f:
            f.seek(-1, 2)
            need_nl = f.read(1) != b"\n"

    with src_csv.open("rb") as src_f, dst_file.open("ab") as out_f:
        if need_nl:
            out_f.write(b"\n")
        _header = src_f.readline()  # skip header line
        shutil.copyfileobj(src_f, out_f, length=1024 * 1024)


def _materialize_effective_raw(version: dict, eff_raw_dir: Path, include_transactions: bool = True) -> None:
    """
    Prepare raw directory combining base files with version overrides (supporting chained appends).
    When ClickHouse handles transactions, pass `include_transactions=False` to avoid copying multi-GB CSVs.
    """
    eff_raw_dir.mkdir(parents=True, exist_ok=True)
    overrides = version.get("file_overrides", {})

    for file_type, spec in ALLOWED_FILE_TYPES.items():
        if file_type == "transactions" and not include_transactions:
            continue

        fname = spec["filename"]
        base_file = BASE_RAW_DIR / fname
        dst_file = eff_raw_dir / fname

        if file_type not in overrides:
            if base_file.exists():
                shutil.copy2(base_file, dst_file)
            continue

        ov = overrides[file_type]
        chain = ov.get("chain") or [{"path": ov["path"], "version_id": version["version_id"]}]
        base_mode = ov.get("base_mode", ov.get("mode", "replace"))

        if base_mode == "append" and spec["format"] == "csv" and base_file.exists():
            shutil.copy2(base_file, dst_file)
            for item in chain:
                _append_csv_stream(dst_file, STORAGE_DIR / item["path"])
        else:
            first_path = STORAGE_DIR / chain[0]["path"]
            shutil.copy2(first_path, dst_file)
            for item in chain[1:]:
                _append_csv_stream(dst_file, STORAGE_DIR / item["path"])


def _fetch_clickhouse_preagg(
    version: dict,
    progress_cb: Callable[[str, int], None],
) -> tuple[pd.DataFrame | None, dict]:
    """
    Sync needed transaction version tags into ClickHouse MergeTree (250k-row chunks)
    and return compact SQL monthly aggregates so Python NEVER loads raw transactions into RAM.
    """
    if not USE_CLICKHOUSE:
        return None, {"clickhouse_used": False, "reason": "USE_CLICKHOUSE=false"}

    client = None
    try:
        from backend import clickhouse_store as ch

        client = ch.get_client()
        ch.ensure_schema(client)

        overrides = version.get("file_overrides", {})
        tx_ov = overrides.get("transactions")

        version_tags: list[str] = []
        ingested_rows = 0

        if tx_ov is None:
            if not ch.has_version_data(client, "v1_baseline"):
                base_tx = BASE_RAW_DIR / "transactions.csv"
                if base_tx.exists():
                    progress_cb("Первичная загрузка базовых транзакций в ClickHouse", 16)
                    ingested_rows += ch.ingest_transactions_csv(client, base_tx, version_tag="v1_baseline")
            version_tags = ["v1_baseline"]
        else:
            base_mode = tx_ov.get("base_mode", tx_ov.get("mode", "replace"))
            chain = tx_ov.get("chain") or [
                {"version_id": tx_ov.get("version_id", version["version_id"]), "path": tx_ov["path"]}
            ]

            if base_mode == "append":
                if not ch.has_version_data(client, "v1_baseline"):
                    base_tx = BASE_RAW_DIR / "transactions.csv"
                    if base_tx.exists():
                        progress_cb("Первичная загрузка базовых транзакций в ClickHouse", 16)
                        ingested_rows += ch.ingest_transactions_csv(client, base_tx, version_tag="v1_baseline")
                version_tags.append("v1_baseline")

            for item in chain:
                vtag = item["version_id"]
                if not ch.has_version_data(client, vtag):
                    progress_cb(f"Потоковая запись транзакций ({vtag}) в ClickHouse", 22)
                    ingested_rows += ch.ingest_transactions_csv(client, STORAGE_DIR / item["path"], version_tag=vtag)
                version_tags.append(vtag)

        progress_cb("SQL-агрегация транзакций в ClickHouse (без загрузки сырых строк в RAM)", 28)
        preagg_df = ch.query_monthly_aggregates(client, version_tags)
        return preagg_df, {
            "clickhouse_used": True,
            "version_tags": version_tags,
            "ingested_rows": ingested_rows,
            "aggregated_rows_returned": int(len(preagg_df)),
        }
    except Exception as exc:
        return None, {"clickhouse_used": False, "reason": str(exc)}
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


class _FastTwoFamilyUplift:
    """Lightweight GLM + LightGBM uplift blend for fast (~30s) interactive retraining."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.glm = None
        self.lgbm = None

    def fit(self, df: pd.DataFrame, mu0: np.ndarray, feat_cols: list[str], cat_cols: list[str]):
        from models import OffsetLGBMUplift, ParametricOffsetGLM

        self.glm = ParametricOffsetGLM().fit(df, mu0)
        self.lgbm = OffsetLGBMUplift(seed=self.seed).fit(df, mu0, feat_cols, cat_cols)
        return self

    def predict_uplift_with_se(self, df: pd.DataFrame, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_glm = self.glm.predict_uplift(df, rate)
        u_lgb = self.lgbm.predict_uplift(df, rate)
        mean = 0.35 * u_glm + 0.65 * u_lgb
        se = np.abs(u_lgb - u_glm) * 0.5
        return mean, se

    def predict_uplift(self, df: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        return self.predict_uplift_with_se(df, rate)[0]


def _run_full_pipeline_retrain(
    version: dict,
    v_dir: Path,
    train_mode: str,
    progress_cb: Callable[[str, int], None],
) -> dict:
    """Rebuild dataset (via ClickHouse SQL agg when available) and retrain ML + segmentation + MILP."""
    import build_dataset
    from models import BaggedStackingUplift, BaselineSpendModel, select_model_features
    from optimizer import build_value_cost_tables, solve_segment_milp
    from run_pipeline import build_user_meta_snapshot
    from segmentation import build_behavioral_user_table, segment_two_level_hybrid

    t0 = time.time()
    eff_raw_dir = v_dir / "effective_raw"
    data_dir = v_dir / "final_data"
    out_dir = v_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Try ClickHouse SQL aggregation first (O(1) RAM, avoids copying/reading raw transactions.csv)
        preagg_tx, ch_info = _fetch_clickhouse_preagg(version, progress_cb)

        progress_cb("Подготовка сырых таблиц новой версии", 32)
        _materialize_effective_raw(version, eff_raw_dir, include_transactions=(preagg_tx is None))

        progress_cb("Пересборка датасета (build_dataset.py)", 38)
        orig_raw, orig_out = build_dataset.RAW_DIR, build_dataset.OUT_DIR
        try:
            build_dataset.RAW_DIR = eff_raw_dir
            build_dataset.OUT_DIR = data_dir
            build_dataset.main(preaggregated_tx=preagg_tx)
        finally:
            build_dataset.RAW_DIR = orig_raw
            build_dataset.OUT_DIR = orig_out

        meta = json.loads((data_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
        train_df = pd.read_parquet(data_dir / "train_dataset.parquet")
        val_df = pd.read_parquet(data_dir / "val_dataset.parquet")
        inf_df = pd.read_parquet(data_dir / "inference_q4_dataset.parquet")
        cats_df = pd.read_parquet(data_dir / "categories_clean.parquet")
        rules = json.loads((eff_raw_dir / "offer_rules.json").read_text(encoding="utf-8"))

        budget_limit = float(meta["budget"]["quarterly_budget_025_rub"])
        lambda_client = float(meta["budget"]["lambda_client_value_weight"])
        max_cats = int(rules["max_categories_per_client_month"])
        rate_grid = [int(r) for r in rules["rate_grid_pct"]]
        feat_cols, cat_cols = select_model_features(
            meta["columns"]["feature_cols"], meta["columns"]["cat_feature_cols"]
        )
        full_25 = pd.concat([train_df, val_df], ignore_index=True)

        progress_cb("Обучение модели базовых трат (LightGBM Tweedie)", 54)
        base_val = BaselineSpendModel(seed=42).fit(train_df, feat_cols, cat_cols, val_df=val_df)
        base_full = BaselineSpendModel(seed=42)
        base_full.blend_w = base_val.blend_w
        base_full.cal_scale = base_val.cal_scale
        base_full.fit(full_25, feat_cols, cat_cols, val_df=None)
        mu0_full_25 = base_full.predict(full_25)
        mu0_q4 = base_full.predict(inf_df)

        if train_mode == "full":
            progress_cb("Обучение 4-семейного ансамбля Uplift (GLM+LGBM+XGB+CatBoost)", 68)
            uplift_model = BaggedStackingUplift(n_folds=3, seed=42).fit(full_25, mu0_full_25, feat_cols, cat_cols)
            stack_weights = uplift_model.meta_weights
            lgb_imps = np.mean(
                [m.model.booster_.feature_importance(importance_type="gain") for m in uplift_model.fold_models["lgbm"]],
                axis=0,
            )
            imp_feat_names = uplift_model.fold_models["lgbm"][0].feat_cols
        else:
            progress_cb("Быстрое обучение Uplift (GLM + LightGBM)", 68)
            uplift_model = _FastTwoFamilyUplift(seed=42).fit(full_25, mu0_full_25, feat_cols, cat_cols)
            stack_weights = {"glm": 0.35, "lgbm": 0.65, "xgb": 0.0, "catboost": 0.0}
            lgb_imps = uplift_model.lgbm.model.booster_.feature_importance(importance_type="gain")
            imp_feat_names = uplift_model.lgbm.feat_cols

        progress_cb("Гибридная сегментация и точная MILP-оптимизация бюджета", 84)
        vc_q4 = build_value_cost_tables(
            inf_df, mu0_q4, uplift_model, horizon_months=3, lambda_client=lambda_client, s0_col="s24_mean"
        )
        vc_q4 = vc_q4[vc_q4["rate_pct"].isin(rate_grid)].reset_index(drop=True)
        if len(vc_q4) == 0:
            raise ValueError("Нет доступных пар (категория, ставка) для оптимизации.")

        q4_user_meta = build_user_meta_snapshot(inf_df)
        q4_u_table = build_behavioral_user_table(inf_df, q4_user_meta, vc_q4)

        robust_alpha = 0.5
        q4_user_segs, q4_diag = segment_two_level_hybrid(
            q4_u_table, vc_q4, budget=budget_limit, n_macro_active=6, robust_alpha=robust_alpha, seed=42
        )
        q4_seg_offers, q4_sub_df, q4_milp_info = solve_segment_milp(
            vc_q4, q4_user_segs, budget=budget_limit, max_cats=max_cats, robust_alpha=robust_alpha
        )

        progress_cb("Экспорт submission.csv, отчёта и данных дашборда", 93)
        _export_segment_outputs(
            vc_q4=vc_q4,
            q4_user_segs=q4_user_segs,
            q4_u_table=q4_u_table,
            q4_seg_offers=q4_seg_offers,
            q4_sub_df=q4_sub_df,
            cats_df=cats_df,
            out_dir=out_dir,
            sub_path=v_dir / "submission.csv",
        )

        imp_df = pd.DataFrame({
            "feature": imp_feat_names,
            "importance_gain": lgb_imps,
        }).sort_values("importance_gain", ascending=False).head(25)
        imp_df.to_csv(out_dir / "uplift_feature_importance.csv", index=False)

        base_report = {}
        if (BASE_OUTPUTS_DIR / "metrics_report.json").exists():
            base_report = json.loads((BASE_OUTPUTS_DIR / "metrics_report.json").read_text(encoding="utf-8"))

        report = {
            "runtime_sec": round(time.time() - t0, 1),
            "retrain_mode": train_mode,
            "clickhouse": ch_info,
            "stacking_full_weights": stack_weights,
            "policy_val_comparison": base_report.get("policy_val_comparison", {}),
            "segmentation_justification_k_sweep": base_report.get("segmentation_justification_k_sweep", []),
            "selected_hyperparams": {
                "n_macro_segments": 8,
                "n_final_hybrid_segments": q4_diag["n_hybrid_segments"],
                "robust_alpha": robust_alpha,
            },
            "q4_final_segment_milp": q4_milp_info,
        }
        (out_dir / "metrics_report.json").write_text(
            json.dumps(_sanitize_json_obj(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        shutil.copy2(out_dir / "metrics_report.json", v_dir / "metrics_report.json")

        _build_dashboard_bundle(data_dir, out_dir, v_dir / "dashboard_data.json")
        return _extract_version_metrics(q4_milp_info, lambda_client=lambda_client)
    finally:
        shutil.rmtree(eff_raw_dir, ignore_errors=True)


def run_retrain_job(job_id: str, version_id: str, train_mode: str = "fast") -> dict:
    """Entry point invoked by the RabbitMQ ML worker for a queued retraining job."""
    version = get_version(version_id)
    if version is None:
        msg = f"Версия '{version_id}' не найдена в реестре."
        update_job(job_id, status="failed", step="Ошибка", error=msg)
        raise KeyError(msg)

    v_dir = VERSIONS_DIR / version_id
    v_dir.mkdir(parents=True, exist_ok=True)

    def _progress(step: str, pct: int) -> None:
        update_job(job_id, status="running", step=step, progress_pct=pct)

    update_version(version_id, status="training")
    _progress("Старт задачи переобучения", 5)

    try:
        if _is_fast_reopt_only(version):
            metrics = _run_fast_reopt(version, v_dir, _progress)
        else:
            metrics = _run_full_pipeline_retrain(version, v_dir, train_mode=train_mode, progress_cb=_progress)

        update_version(version_id, status="ready", metrics=metrics)
        atomic_copy_file(v_dir / "dashboard_data.json", DASHBOARD_PUBLIC_JSON)
        update_job(job_id, status="done", step="Готово", progress_pct=100, metrics=metrics)
        return metrics
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        update_version(version_id, status="failed")
        update_job(job_id, status="failed", step="Ошибка переобучения", error=err_text)
        raise
