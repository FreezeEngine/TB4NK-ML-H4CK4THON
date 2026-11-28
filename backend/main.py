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
"""

from __future__ import annotations

import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pika
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_registry()
    yield


app = FastAPI(
    title="Cashback ML Retraining & Dataset Versioning API",
    version="1.0.0",
    lifespan=lifespan,
)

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
        raise HTTPException(status_code=500, detail=f"Ошибка при сохранении файла: {exc}") from exc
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
        err_msg = f"Не удалось поставить задачу в RabbitMQ ({RABBITMQ_URL}): {exc}"
        update_job(job["job_id"], status="failed", step="Ошибка очереди RabbitMQ", error=err_msg)
        raise HTTPException(status_code=503, detail=err_msg) from exc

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
