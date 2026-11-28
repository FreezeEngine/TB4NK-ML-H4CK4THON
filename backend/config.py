"""Centralized configuration for FastAPI API, RabbitMQ worker, and ClickHouse store."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(os.getenv("APP_ROOT_DIR", Path(__file__).resolve().parent.parent))
BASE_RAW_DIR = Path(os.getenv("BASE_RAW_DIR", ROOT_DIR / "hackathon_cashback"))
BASE_OUTPUTS_DIR = Path(os.getenv("BASE_OUTPUTS_DIR", ROOT_DIR / "outputs"))
BASE_FINAL_DATA_DIR = Path(os.getenv("BASE_FINAL_DATA_DIR", ROOT_DIR / "final_data"))
BASE_SUBMISSION_PATH = Path(os.getenv("BASE_SUBMISSION_PATH", ROOT_DIR / "submission.csv"))
DASHBOARD_PUBLIC_JSON = Path(
    os.getenv("DASHBOARD_PUBLIC_JSON", ROOT_DIR / "dashboard-web" / "public" / "data" / "dashboard_data.json")
)

STORAGE_DIR = Path(os.getenv("STORAGE_DIR", ROOT_DIR / "storage"))
VERSIONS_DIR = STORAGE_DIR / "versions"
REGISTRY_PATH = STORAGE_DIR / "registry.json"

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/%2F")
RETRAIN_QUEUE = os.getenv("RETRAIN_QUEUE", "retrain_queue")

CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "clickhouse")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "")
CLICKHOUSE_DB = os.getenv("CLICKHOUSE_DB", "cashback")
USE_CLICKHOUSE = os.getenv("USE_CLICKHOUSE", "true").lower() in ("1", "true", "yes")
