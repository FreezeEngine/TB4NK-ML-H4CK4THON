"""Strict schema and domain validation for uploaded dataset files."""

from __future__ import annotations

import json
import math
from pathlib import Path
import pandas as pd

ALLOWED_FILE_TYPES: dict[str, dict] = {
    "categories": {
        "filename": "categories.csv",
        "format": "csv",
        "required_cols": {"category_id", "slug", "name", "eligible", "m_c", "r_max_pct"},
        "fast_reopt_only": True,
    },
    "offer_rules": {
        "filename": "offer_rules.json",
        "format": "json",
        "required_keys": {
            "max_categories_per_client_month",
            "rate_grid_pct",
            "budget_share_of_organic_spend",
            "lambda_client_value_weight",
        },
        "fast_reopt_only": True,
    },
    "users": {
        "filename": "users.csv",
        "format": "csv",
        "required_cols": {
            "user_id", "gender", "birth_year", "age_at_window_end",
            "home_city", "region", "income_rub_year", "income_kind",
            "total_debt_rub", "num_cards", "employment_type", "client_since_year",
            "is_salary_client", "has_deposit", "segment", "uses_app", "push_opt_in", "credit_score",
        },
        "fast_reopt_only": False,
    },
    "cards": {
        "filename": "cards.csv",
        "format": "csv",
        "required_cols": {"user_id", "card_index", "card_type", "has_chip", "credit_limit_rub", "open_ym"},
        "fast_reopt_only": False,
    },
    "offers_log": {
        "filename": "offers_log.csv",
        "format": "csv",
        "required_cols": {"user_id", "month", "category_id", "rate_pct"},
        "fast_reopt_only": False,
    },
    "transactions": {
        "filename": "transactions.csv",
        "format": "csv",
        "required_cols": {
            "tx_id", "user_id", "card_index", "ts", "amount_rub",
            "cashback_rub", "channel", "mcc", "category_id", "error",
        },
        "fast_reopt_only": False,
    },
}


class ValidationError(ValueError):
    """Raised when an uploaded dataset file fails schema or domain checks."""


def validate_uploaded_file(file_type: str, file_path: Path) -> dict:
    """
    Validate file extension, delimiter, required columns/keys, and sample values.
    Streams only the first 5,000 rows for CSV so even multi-GB files validate in <1s.
    """
    if file_type not in ALLOWED_FILE_TYPES:
        raise ValidationError(
            f"Неизвестный file_type='{file_type}'. Допустимые: {sorted(ALLOWED_FILE_TYPES.keys())}"
        )

    spec = ALLOWED_FILE_TYPES[file_type]
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise ValidationError("Загруженный файл пуст.")

    if spec["format"] == "json":
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValidationError(f"Некорректный JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValidationError("JSON должен быть объектом (словарём).")
        missing = spec["required_keys"] - set(payload.keys())
        if missing:
            raise ValidationError(f"В offer_rules.json не хватает ключей: {sorted(missing)}")

        try:
            bud = float(payload["budget_share_of_organic_spend"])
            lam = float(payload["lambda_client_value_weight"])
            max_cats = int(payload["max_categories_per_client_month"])
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Некорректные числовые параметры в offer_rules.json: {exc}") from exc

        if not math.isfinite(bud) or not (0.0 < bud <= 0.1):
            raise ValidationError(f"budget_share_of_organic_spend={bud} вне диапазона (0, 0.1].")
        if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
            raise ValidationError(f"lambda_client_value_weight={lam} вне диапазона [0, 1].")
        if max_cats < 1 or max_cats > 22:
            raise ValidationError(f"max_categories_per_client_month={max_cats} вне диапазона [1, 22].")

        rate_grid = payload["rate_grid_pct"]
        if not isinstance(rate_grid, list) or len(rate_grid) == 0:
            raise ValidationError("В offer_rules.json поле rate_grid_pct должно быть непустым списком целых чисел.")
        try:
            rates_int = [int(r) for r in rate_grid]
        except (TypeError, ValueError) as exc:
            raise ValidationError("В offer_rules.json все элементы rate_grid_pct должны быть целыми числами.") from exc
        if any(r <= 0 or r > 50 for r in rates_int):
            raise ValidationError("В offer_rules.json ставки rate_grid_pct должны быть в диапазоне (0, 50].")

        return {"format": "json", "keys": len(payload), "size_bytes": file_path.stat().st_size}

    # CSV validation (header + sample of 5,000 rows for speed & O(1) RAM)
    try:
        sample = pd.read_csv(file_path, sep=";", nrows=5000, low_memory=False)
    except Exception as exc:
        raise ValidationError(f"Не удалось прочитать CSV с разделителем ';': {exc}") from exc

    if len(sample) == 0:
        raise ValidationError("CSV-файл не содержит ни одной строки данных.")

    cols = set(sample.columns)
    missing_cols = spec["required_cols"] - cols
    if missing_cols:
        raise ValidationError(
            f"В файле '{file_type}' не хватает обязательных колонок: {sorted(missing_cols)}. "
            f"Проверьте разделитель ';' и названия колонок."
        )

    # File-specific domain checks on sample
    if file_type == "categories":
        cat_ids = pd.to_numeric(sample["category_id"], errors="coerce")
        if cat_ids.isna().any():
            raise ValidationError("В categories.csv колонка category_id должна содержать целые числа без пропусков.")
        if cat_ids.duplicated().any():
            raise ValidationError("В categories.csv обнаружены дубликаты category_id.")
        m_c_num = pd.to_numeric(sample["m_c"], errors="coerce")
        if m_c_num.isna().any() or (m_c_num < 0).any() or (m_c_num > 1).any():
            raise ValidationError("В categories.csv значения m_c должны быть числами в диапазоне [0, 1].")
        elig_num = pd.to_numeric(sample["eligible"], errors="coerce")
        if elig_num.isna().any() or not set(elig_num.astype(int).unique()).issubset({0, 1}):
            raise ValidationError("В categories.csv колонка eligible должна содержать только 0 или 1.")
        if (elig_num.astype(int) == 1).sum() == 0:
            raise ValidationError("В categories.csv должна быть хотя бы одна категория с eligible=1.")
        rmax_num = pd.to_numeric(sample["r_max_pct"], errors="coerce")
        if rmax_num.isna().any() or (rmax_num < 0).any():
            raise ValidationError("В categories.csv колонка r_max_pct должна содержать неотрицательные числа.")
    elif file_type == "users":
        uid_num = pd.to_numeric(sample["user_id"], errors="coerce")
        if uid_num.isna().any():
            raise ValidationError("В users.csv обнаружены пропуски или нечисловые значения в user_id.")
        if uid_num.duplicated().any():
            raise ValidationError("В users.csv обнаружены дубликаты user_id.")
        g_vals = set(sample["gender"].astype("string").str.strip().str.lower().dropna().unique())
        bad_g = g_vals - {"female", "f", "male", "m"}
        if bad_g or sample["gender"].isna().any():
            raise ValidationError(f"В users.csv недопустимые значения gender: {sorted(bad_g)}.")
        seg_vals = set(sample["segment"].astype("string").str.strip().str.lower().dropna().unique())
        bad_seg = seg_vals - {"mass", "affluent", "premium"}
        if bad_seg or sample["segment"].isna().any():
            raise ValidationError(f"В users.csv недопустимые значения segment: {sorted(bad_seg)}.")
    elif file_type == "cards":
        if sample["user_id"].isna().any() or sample["card_index"].isna().any():
            raise ValidationError("В cards.csv обнаружены пропуски в user_id или card_index.")
        ym_ok = sample["open_ym"].astype(str).str.match(r"^\d{4}-\d{2}$")
        if not ym_ok.all():
            raise ValidationError("В cards.csv колонка open_ym должна быть в формате 'ГГГГ-ММ'.")
    elif file_type == "offers_log":
        if sample["user_id"].isna().any() or sample["category_id"].isna().any():
            raise ValidationError("В offers_log.csv обнаружены пропуски в user_id или category_id.")
        mo_ok = sample["month"].astype(str).str.match(r"^\d{4}-\d{2}$")
        if not mo_ok.all():
            raise ValidationError("В offers_log.csv колонка month должна быть в формате 'ГГГГ-ММ'.")
        rate_num = pd.to_numeric(sample["rate_pct"], errors="coerce")
        if rate_num.isna().any() or (rate_num <= 0).any():
            raise ValidationError("В offers_log.csv ставка rate_pct должна быть числом > 0.")
    elif file_type == "transactions":
        parsed_ts = pd.to_datetime(sample["ts"].head(200), errors="coerce")
        if parsed_ts.isna().mean() > 0.05:
            raise ValidationError(
                "В transactions.csv колонка ts должна содержать валидные даты ('ГГГГ-ММ-ДД ЧЧ:ММ')."
            )
        amt_num = pd.to_numeric(sample["amount_rub"], errors="coerce")
        if amt_num.isna().mean() > 0.01:
            raise ValidationError("В transactions.csv колонка amount_rub должна быть числовой.")

    return {
        "format": "csv",
        "columns_checked": len(cols),
        "sample_rows_checked": int(len(sample)),
        "size_bytes": file_path.stat().st_size,
    }
