"""
ClickHouse analytical store for scalable transaction storage & monthly aggregation.

Designed for 3M -> 30M -> 3B rows:
  - Raw transactions stored in MergeTree partitioned by month (`month`)
    and sorted by `(version_tag, user_id, category_id, month, tx_id)`.
  - Chunked streaming inserts (250k rows/chunk) keep Python RAM < 300 MB.
  - Monthly aggregation executes inside ClickHouse C++ engine grouped by
    `(user_id, month, category_id, card_index)` across ALL categories, returning
    only compact aggregated rows (~200k-700k rows even for 3B raw transactions)
    so Python NEVER loads raw `transactions.csv` into Pandas RAM.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from backend.config import (
    CLICKHOUSE_DB,
    CLICKHOUSE_HOST,
    CLICKHOUSE_PASSWORD,
    CLICKHOUSE_PORT,
    CLICKHOUSE_USER,
)


def get_client():
    import clickhouse_connect

    bootstrap = clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )
    try:
        bootstrap.command(f"CREATE DATABASE IF NOT EXISTS `{CLICKHOUSE_DB}`")
    finally:
        bootstrap.close()

    return clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
        database=CLICKHOUSE_DB,
    )


def ensure_schema(client) -> None:
    client.command(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            version_tag String,
            tx_id Int64,
            user_id Int32,
            card_index Int16,
            ts_str String,
            month String,
            amount_rub Float64,
            cashback_rub Float64,
            channel LowCardinality(String),
            mcc Int32,
            category_id Int16,
            has_error UInt8
        )
        ENGINE = MergeTree
        PARTITION BY month
        ORDER BY (version_tag, user_id, category_id, month, tx_id)
        """
    )


def has_version_data(client, version_tag: str) -> bool:
    res = client.query(
        "SELECT count() FROM transactions WHERE version_tag = {vt:String}",
        parameters={"vt": version_tag},
    )
    return int(res.result_rows[0][0]) > 0


def ingest_transactions_csv(
    client,
    csv_path: Path,
    version_tag: str,
    replace_existing: bool = True,
    chunksize: int = 250_000,
) -> int:
    """Stream transactions.csv into ClickHouse in 250k-row chunks (O(1) RAM)."""
    ensure_schema(client)
    if replace_existing and has_version_data(client, version_tag):
        client.command(
            "ALTER TABLE transactions DELETE WHERE version_tag = {vt:String} SETTINGS mutations_sync = 1",
            parameters={"vt": version_tag},
        )

    total_rows = 0
    usecols = [
        "tx_id", "user_id", "card_index", "ts", "amount_rub",
        "cashback_rub", "channel", "mcc", "category_id", "error",
    ]
    for chunk in pd.read_csv(csv_path, sep=";", usecols=usecols, chunksize=chunksize, low_memory=False):
        df = pd.DataFrame({
            "version_tag": version_tag,
            "tx_id": chunk["tx_id"].astype("int64"),
            "user_id": chunk["user_id"].astype("int32"),
            "card_index": chunk["card_index"].astype("int16"),
            "ts_str": chunk["ts"].astype(str),
            "month": chunk["ts"].astype(str).str.slice(0, 7),
            "amount_rub": chunk["amount_rub"].astype("float64"),
            "cashback_rub": chunk["cashback_rub"].astype("float64"),
            "channel": chunk["channel"].fillna("").astype(str),
            "mcc": chunk["mcc"].astype("int32"),
            "category_id": chunk["category_id"].astype("int16"),
            "has_error": chunk["error"].notna().astype("uint8"),
        })
        client.insert_df("transactions", df)
        total_rows += len(df)
    return total_rows


def query_monthly_aggregates(client, version_tags: list[str]) -> pd.DataFrame:
    """
    Aggregate raw transactions inside ClickHouse into compact
    (user_id, month, category_id, card_index) rows across ALL categories.

    Preserves 100% of information needed for:
      - `um_all` (all 24 categories, channel + credit shares)
      - `u24` (2024 organic spend, HHI, shares)
      - `panel_monthly` (eligible categories x 21 months)
      - exact `s0_2024` budget & cashback checksums
    """
    if not version_tags:
        raise ValueError("version_tags must be non-empty")

    sql = """
        SELECT
            user_id,
            month,
            category_id,
            card_index,
            sumIf(amount_rub, amount_rub > 0) AS pos_amt,
            sumIf(amount_rub, amount_rub > 0 AND has_error = 0) AS pos_clean_amt,
            sumIf(-amount_rub, amount_rub < 0) AS refund_amt,
            sumIf(amount_rub, amount_rub > 0 AND channel = 'Online') AS pos_online_amt,
            sumIf(amount_rub, amount_rub > 0 AND channel = 'NFC') AS pos_nfc_amt,
            sumIf(amount_rub, amount_rub > 0 AND channel = 'Chip') AS pos_chip_amt,
            countIf(amount_rub > 0) AS n_pos,
            countIf(amount_rub > 0 AND has_error = 0) AS n_pos_clean,
            countIf(amount_rub > 0 AND has_error = 1) AS n_pos_err,
            countIf(amount_rub < 0) AS n_refund,
            countIf(amount_rub = 0) AS n_zero,
            sum(cashback_rub) AS cashback_rub
        FROM transactions
        WHERE version_tag IN {vtags:Array(String)}
        GROUP BY user_id, month, category_id, card_index
    """
    return client.query_df(sql, parameters={"vtags": list(version_tags)})
