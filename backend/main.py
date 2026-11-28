"""
FastAPI backend for dataset upload, schema validation, version history, and async ML retraining.

Endpoints:
  - GET  /api/health
  - POST /api/datasets/upload                  (multipart upload + streaming validation -> new version)
  - POST /api/retrain                          (enqueue retraining job into RabbitMQ)
  - GET  /api/jobs                             (list all jobs)
  - GET  /api/jobs/{job_id}                    (live job status & progress)
  - GET  /api/versions                         (dataset version history + active_version_id)
  - POST /api/versions/{version_id}/activate   (switch active dashboard version)
  - GET  /api/versions/{version_id}/dashboard  (stream version's dashboard_data.json)
  - GET  /api/versions/{version_id}/submission (download version's submission.csv)
  - GET  /api/dashboard                        (public: active version's dashboard_data.json)

Access model:
  * Read-only endpoints (GET/HEAD) are always anonymous, so the public dashboard works
    without credentials.
  * Every mutating /api/* request is rejected with HTTP 401 unless either the
    RETRAIN_OPERATOR_TOKEN environment variable is unset (protection disabled -> unchanged
    local Compose behaviour) or the request carries the exact token in the
    `X-Operator-Token` header. The token is compared in constant time.
    `OPERATOR_API_TOKEN` is accepted as an alias of the variable name.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pika
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.config import (
    CLICKHOUSE_DB,
    CLICKHOUSE_HOST,
    CLICKHOUSE_PORT,
    DASHBOARD_PUBLIC_JSON,
    RABBITMQ_URL,
    RETRAIN_QUEUE,
    STORAGE_DIR,
    USE_CLICKHOUSE,
    VERSIONS_DIR,
)
from backend.storage import (
    atomic_copy_file,
    create_job,
    create_version,
    find_active_job,
    get_job,
    get_version,
    load_registry,
    set_active_version,
    set_version_file_path,
    update_job,
)
from backend.validators import ALLOWED_FILE_TYPES, ValidationError, validate_uploaded_file


logger = logging.getLogger("backend.main")

OPERATOR_TOKEN_ENV = "RETRAIN_OPERATOR_TOKEN"
# Deploy files have used both spellings; accept either so a renamed variable can never
# silently leave the write API open. The canonical name wins when both are set.
OPERATOR_TOKEN_ENV_ALIASES = ("OPERATOR_API_TOKEN",)
OPERATOR_TOKEN_HEADER = "x-operator-token"
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
PROTECTED_PATH_PREFIX = "/api/"

MISSING_TOKEN_DETAIL = (
    "Требуется токен оператора: передайте его в заголовке X-Operator-Token "
    "(поле «Пароль оператора» в окне «Управление датасетом»)."
)
INVALID_TOKEN_DETAIL = (
    "Неверный токен оператора. Проверьте значение OPERATOR_API_TOKEN на бэкенде и повторите попытку."
)


def operator_token_from_env() -> str:
    """Operator token configured on the server. Empty string means protection is disabled."""
    for name in (OPERATOR_TOKEN_ENV, *OPERATOR_TOKEN_ENV_ALIASES):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def tokens_equal(provided: str, expected: str) -> bool:
    """Constant-time token comparison; encodes first so non-ASCII tokens never raise."""
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except (UnicodeEncodeError, TypeError):  # pragma: no cover - defensive
        return False


def _header_value(scope: dict, header_name: str) -> str:
    target = header_name.encode("latin-1")
    for key, value in scope.get("headers") or []:
        if key.lower() == target:
            return value.decode("latin-1")
    return ""


def _operator_auth_error(detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={"detail": detail},
        headers={
            "WWW-Authenticate": 'OperatorToken realm="retrain"',
            "Cache-Control": "no-store",
        },
    )


class OperatorTokenMiddleware:
    """Deny-by-default guard for mutating /api/* requests.

    Read-only routes stay anonymous (public dashboard), and when OPERATOR_API_TOKEN is
    unset every request passes through, so local Compose deployments keep working.
    Implemented as pure ASGI middleware to leave request/response streaming (large CSV
    uploads, FileResponse downloads) untouched.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        method = scope.get("method", "")
        path = scope.get("path", "")
        if method not in MUTATING_METHODS or not path.startswith(PROTECTED_PATH_PREFIX):
            return await self.app(scope, receive, send)

        expected = operator_token_from_env()
        if not expected:
            return await self.app(scope, receive, send)

        provided = _header_value(scope, OPERATOR_TOKEN_HEADER)
        if not provided:
            response = _operator_auth_error(MISSING_TOKEN_DETAIL)
        elif not tokens_equal(provided, expected):
            client = (scope.get("client") or ("unknown", 0))[0]
            logger.warning(
                "Отклонён изменяющий запрос %s %s от %s: неверный токен оператора",
                method,
                path,
                client,
            )
            response = _operator_auth_error(INVALID_TOKEN_DETAIL)
        else:
            return await self.app(scope, receive, send)

        await response(scope, receive, send)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not operator_token_from_env():
        logger.warning(
            "RETRAIN_OPERATOR_TOKEN не задан: изменяющие /api-запросы принимаются без авторизации "
            "(допустимо только для локального запуска)."
        )
    load_registry()
    yield


app = FastAPI(
    title="Cashback ML Retraining & Dataset Versioning API",
    version="1.0.0",
    lifespan=lifespan,
)

# Registered before CORS on purpose: Starlette wraps the stack in reverse insertion
# order, so CORSMiddleware ends up outermost and the 401 responses above still carry
# CORS headers when a browser calls a cross-origin API.
app.add_middleware(OperatorTokenMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RetrainRequest(BaseModel):
    version_id: str
    train_mode: Literal["fast", "full"] = "fast"


def _safe_version_dir(version_id: str) -> tuple[dict, Path]:
    """Validate that `version_id` exists in registry and cannot traverse outside VERSIONS_DIR."""
    version = get_version(version_id)
    if version is None:
        raise HTTPException(status_code=404, detail=f"Версия '{version_id}' не найдена.")
    base = VERSIONS_DIR.resolve()
    target = (VERSIONS_DIR / version_id).resolve()
    if target.parent != base:
        raise HTTPException(status_code=400, detail="Некорректный идентификатор версии.")
    return version, target


def _publish_retrain_task(payload: dict) -> None:
    params = pika.URLParameters(RABBITMQ_URL)
    params.socket_timeout = 10
    conn = pika.BlockingConnection(params)
    try:
        ch = conn.channel()
        ch.queue_declare(queue=RETRAIN_QUEUE, durable=True)
        ch.basic_publish(
            exchange="",
            routing_key=RETRAIN_QUEUE,
            body=json.dumps(payload).encode("utf-8"),
            properties=pika.BasicProperties(delivery_mode=2),  # persistent message
        )
    finally:
        conn.close()


@app.get("/api/health")
def health() -> dict:
    reg = load_registry()
    return {
        "status": "ok",
        "active_version_id": reg["active_version_id"],
        "n_versions": len(reg["versions"]),
        "n_jobs": len(reg["jobs"]),
        "queue": RETRAIN_QUEUE,
        "clickhouse": {
            "enabled": USE_CLICKHOUSE,
            "host": CLICKHOUSE_HOST,
            "port": CLICKHOUSE_PORT,
            "database": CLICKHOUSE_DB,
        },
        "allowed_file_types": sorted(ALLOWED_FILE_TYPES.keys()),
    }


@app.post("/api/datasets/upload")
async def upload_dataset_file(
    file: UploadFile = File(...),
    file_type: str = Form(...),
    mode: Literal["replace", "append"] = Form("replace"),
    base_version_id: str | None = Form(None),
    comment: str = Form(""),
) -> dict:
    if file_type not in ALLOWED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестный file_type='{file_type}'. Допустимые: {sorted(ALLOWED_FILE_TYPES.keys())}",
        )

    spec = ALLOWED_FILE_TYPES[file_type]
    if mode == "append" and spec["format"] != "csv":
        raise HTTPException(
            status_code=400,
            detail=f"Режим 'append' поддерживается только для CSV-файлов (для '{file_type}' используйте 'replace').",
        )

    reg = load_registry()
    parent_id = base_version_id or reg["active_version_id"]
    if get_version(parent_id) is None:
        raise HTTPException(status_code=404, detail=f"Базовая версия '{parent_id}' не найдена.")

    # Stream uploaded file to a temporary path in 1 MB chunks (O(1) RAM even for multi-GB files)
    tmp_dir = STORAGE_DIR / "tmp_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}_{spec['filename']}"

    try:
        with tmp_path.open("wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                out_f.write(chunk)

        validation_info = validate_uploaded_file(file_type, tmp_path)

        version_entry = create_version(
            parent_version_id=parent_id,
            file_type=file_type,
            stored_rel_path="",
            upload_mode=mode,
            comment=comment,
            validation_info=validation_info,
        )
        version_id = version_entry["version_id"]
        final_raw_path = VERSIONS_DIR / version_id / "raw" / spec["filename"]
        final_raw_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_path), str(final_raw_path))

        rel_path = str(final_raw_path.relative_to(STORAGE_DIR)).replace("\\", "/")
        version_entry = set_version_file_path(version_id, file_type, rel_path)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # Never echo raw exception text (paths, connection strings) on a public API.
        logger.exception("Ошибка при сохранении загруженного файла '%s'", spec["filename"])
        raise HTTPException(
            status_code=500,
            detail="Не удалось сохранить файл в хранилище версий. Подробности — в логах backend-api.",
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "status": "uploaded",
        "version": version_entry,
        "fast_reopt_only": spec["fast_reopt_only"],
    }


@app.post("/api/retrain", status_code=202)
def enqueue_retrain(req: RetrainRequest) -> dict:
    version = get_version(req.version_id)
    if version is None:
        raise HTTPException(status_code=404, detail=f"Версия '{req.version_id}' не найдена.")

    active_job = find_active_job(req.version_id)
    if active_job is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Для версии '{req.version_id}' уже выполняется задача '{active_job['job_id']}' ({active_job['status']}).",
        )

    job = create_job(version_id=req.version_id, train_mode=req.train_mode)
    try:
        _publish_retrain_task(
            {
                "job_id": job["job_id"],
                "version_id": req.version_id,
                "train_mode": req.train_mode,
            }
        )
    except Exception as exc:
        # The AMQP URL carries credentials and the job registry is readable through the
        # public /api/jobs route, so neither the URL nor the raw exception text may be
        # echoed back or stored here. Diagnostics go to the backend log only.
        logger.exception(
            "Не удалось поставить задачу %s (версия %s) в очередь RabbitMQ",
            job["job_id"],
            req.version_id,
        )
        safe_msg = (
            "Не удалось поставить задачу в очередь RabbitMQ. "
            "Подробности — в логах backend-api."
        )
        update_job(
            job["job_id"],
            status="failed",
            step="Ошибка очереди RabbitMQ",
            error=safe_msg,
        )
        raise HTTPException(status_code=503, detail=safe_msg) from exc

    return {"status": "queued", "job": job}


@app.get("/api/jobs")
def list_jobs() -> dict:
    reg = load_registry()
    return {"jobs": list(reversed(reg["jobs"]))}


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str) -> dict:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Задача '{job_id}' не найдена.")
    return job


@app.get("/api/versions")
def list_versions() -> dict:
    reg = load_registry()
    return {
        "active_version_id": reg["active_version_id"],
        "versions": list(reversed(reg["versions"])),
    }


@app.get("/api/dashboard")
def get_active_dashboard() -> FileResponse:
    """Serve the active version's dashboard JSON anonymously (Cache-Control: no-store).

    Falls back to the checked-in dashboard file when the active version has no rendered
    data yet, so the public dashboard degrades instead of returning a JSON error.
    """
    reg = load_registry()
    active_id = reg["active_version_id"]

    candidates: list[Path] = []
    if get_version(active_id) is not None:
        base = VERSIONS_DIR.resolve()
        v_dir = (VERSIONS_DIR / active_id).resolve()
        if v_dir.parent == base:
            candidates.append(v_dir / "dashboard_data.json")
    candidates.append(DASHBOARD_PUBLIC_JSON)

    for candidate in candidates:
        if candidate.exists():
            return FileResponse(
                path=candidate,
                media_type="application/json",
                headers={"Cache-Control": "no-store"},
            )

    raise HTTPException(
        status_code=404,
        detail=f"Данные дашборда для активной версии '{active_id}' не найдены.",
    )


@app.post("/api/versions/{version_id}/activate")
def activate_version(version_id: str) -> dict:
    version, v_dir = _safe_version_dir(version_id)
    if version.get("status") != "ready":
        raise HTTPException(
            status_code=409,
            detail=f"Версия '{version_id}' имеет статус '{version.get('status')}'. Активировать можно только 'ready'.",
        )

    v_json = v_dir / "dashboard_data.json"
    if not v_json.exists():
        raise HTTPException(status_code=404, detail=f"Файл dashboard_data.json для '{version_id}' не найден.")

    atomic_copy_file(v_json, DASHBOARD_PUBLIC_JSON)
    try:
        updated_version = set_active_version(version_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {"status": "activated", "active_version_id": version_id, "version": updated_version}


@app.get("/api/versions/{version_id}/dashboard")
def get_version_dashboard(version_id: str):
    _version, v_dir = _safe_version_dir(version_id)
    v_json = v_dir / "dashboard_data.json"
    if not v_json.exists():
        raise HTTPException(status_code=404, detail=f"Данные дашборда для '{version_id}' не найдены.")
    return FileResponse(path=v_json, media_type="application/json")


@app.get("/api/versions/{version_id}/submission")
def download_version_submission(version_id: str):
    _version, v_dir = _safe_version_dir(version_id)
    sub_path = v_dir / "submission.csv"
    if not sub_path.exists():
        raise HTTPException(status_code=404, detail=f"Файл submission.csv для '{version_id}' не найден.")
    return FileResponse(
        path=sub_path,
        media_type="text/csv",
        filename=f"submission_{version_id}.csv",
    )
