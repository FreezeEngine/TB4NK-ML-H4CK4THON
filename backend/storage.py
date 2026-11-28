"""File-backed version & job registry with cross-process locking and atomic JSON writes."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.config import (
    BASE_OUTPUTS_DIR,
    BASE_SUBMISSION_PATH,
    DASHBOARD_PUBLIC_JSON,
    REGISTRY_PATH,
    ROOT_DIR,
    STORAGE_DIR,
    VERSIONS_DIR,
)

_THREAD_LOCK = threading.Lock()
_LOCK_FILE = STORAGE_DIR / ".registry.lock"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextlib.contextmanager
def _registry_lock(timeout_sec: float = 15.0):
    """Cross-process + intra-process lock so backend-api and ml-worker never corrupt registry.json."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCK:
        f = _LOCK_FILE.open("a+b")
        locked = False
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                locked = True
            else:
                import msvcrt
                # Ensure lock file has at least 1 byte for msvcrt.locking
                f.seek(0, os.SEEK_END)
                if f.tell() == 0:
                    f.write(b"\0")
                    f.flush()
                deadline = time.monotonic() + timeout_sec
                while True:
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Не удалось получить блокировку реестра за {timeout_sec:.0f}с."
                            ) from exc
                        time.sleep(0.02)
            yield
        finally:
            if locked:
                try:
                    if os.name == "posix":
                        import fcntl
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    else:
                        import msvcrt
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            f.close()


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` using a unique PID+UUID temp file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_registry_unlocked() -> dict:
    if not REGISTRY_PATH.exists():
        return _seed_initial_registry_unlocked()
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def load_registry() -> dict:
    with _registry_lock():
        return _read_registry_unlocked()


def save_registry(reg: dict) -> None:
    with _registry_lock():
        _atomic_write_json(REGISTRY_PATH, reg)


def _seed_initial_registry_unlocked() -> dict:
    """Seed v1_baseline from existing trained outputs so history is ready immediately."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)

    v1_dir = VERSIONS_DIR / "v1_baseline"
    v1_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    metrics_path = BASE_OUTPUTS_DIR / "metrics_report.json"
    if metrics_path.exists():
        rep = json.loads(metrics_path.read_text(encoding="utf-8"))
        q4 = rep.get("q4_final_segment_milp", {})
        sc = float(q4.get("expected_score_rub", 0.0))
        cb = float(q4.get("expected_cashback_rub", 0.0))
        metrics = {
            "expected_score_rub": round(sc, 2),
            "direct_pnl_rub": round(sc - 0.3 * cb, 2),
            "budget_used_rub": round(float(q4.get("budget_used_rub", 0.0)), 2),
            "budget_util_pct": round(float(q4.get("budget_util_pct", 0.0)), 2),
            "n_client_offers": int(q4.get("n_client_offers", 0)),
            "n_clients_covered": int(q4.get("n_clients_covered", 0)),
        }
        shutil.copy2(metrics_path, v1_dir / "metrics_report.json")

    if BASE_SUBMISSION_PATH.exists():
        shutil.copy2(BASE_SUBMISSION_PATH, v1_dir / "submission.csv")

    default_dash = ROOT_DIR / "dashboard-web" / "public" / "data" / "dashboard_data.json"
    if DASHBOARD_PUBLIC_JSON.exists():
        shutil.copy2(DASHBOARD_PUBLIC_JSON, v1_dir / "dashboard_data.json")
    elif default_dash.exists():
        shutil.copy2(default_dash, v1_dir / "dashboard_data.json")

    reg = {
        "active_version_id": "v1_baseline",
        "versions": [
            {
                "version_id": "v1_baseline",
                "parent_version_id": None,
                "created_at": _utc_now(),
                "status": "ready",
                "comment": "Исходный датасет хакатона (базовая версия)",
                "updated_files": [],
                "file_overrides": {},
                "metrics": metrics,
            }
        ],
        "jobs": [],
    }
    _atomic_write_json(REGISTRY_PATH, reg)
    return reg


def get_version(version_id: str) -> dict | None:
    reg = load_registry()
    for v in reg["versions"]:
        if v["version_id"] == version_id:
            return v
    return None


def create_version(
    parent_version_id: str,
    file_type: str,
    stored_rel_path: str,
    upload_mode: str,
    comment: str,
    validation_info: dict,
) -> dict:
    with _registry_lock():
        reg = _read_registry_unlocked()
        parent = next((v for v in reg["versions"] if v["version_id"] == parent_version_id), None)
        if parent is None:
            raise KeyError(f"Базовая версия '{parent_version_id}' не найдена.")

        next_num = len(reg["versions"]) + 1
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        version_id = f"v{next_num}_{ts_tag}"

        v_dir = VERSIONS_DIR / version_id
        (v_dir / "raw").mkdir(parents=True, exist_ok=True)
        (v_dir / "outputs").mkdir(parents=True, exist_ok=True)

        # Inherit previous file overrides and build append_chain cleanly
        overrides = json.loads(json.dumps(parent.get("file_overrides", {})))
        prev_ov = overrides.get(file_type)

        if upload_mode == "append" and prev_ov is not None:
            base_mode = prev_ov.get("base_mode", prev_ov.get("mode", "append"))
            chain = list(
                prev_ov.get(
                    "chain",
                    [{"version_id": prev_ov.get("version_id", parent_version_id), "path": prev_ov["path"]}],
                )
            )
            chain.append({"version_id": version_id, "path": stored_rel_path})
        elif upload_mode == "append":
            base_mode = "append"
            chain = [{"version_id": version_id, "path": stored_rel_path}]
        else:
            base_mode = "replace"
            chain = [{"version_id": version_id, "path": stored_rel_path}]

        overrides[file_type] = {
            "version_id": version_id,
            "path": stored_rel_path,
            "mode": upload_mode,
            "base_mode": base_mode,
            "chain": chain,
            "uploaded_at": _utc_now(),
            "validation": validation_info,
        }

        entry = {
            "version_id": version_id,
            "parent_version_id": parent_version_id,
            "created_at": _utc_now(),
            "status": "uploaded",
            "comment": comment or f"Обновление {file_type} ({upload_mode})",
            "updated_files": [file_type],
            "file_overrides": overrides,
            "metrics": {},
        }
        reg["versions"].append(entry)
        _atomic_write_json(REGISTRY_PATH, reg)
        return entry


def set_version_file_path(version_id: str, file_type: str, stored_rel_path: str) -> dict:
    """Atomically set the stored relative path on a newly created version."""
    with _registry_lock():
        reg = _read_registry_unlocked()
        for v in reg["versions"]:
            if v["version_id"] == version_id:
                ov = v["file_overrides"][file_type]
                ov["path"] = stored_rel_path
                if ov.get("chain"):
                    ov["chain"][-1]["path"] = stored_rel_path
                _atomic_write_json(REGISTRY_PATH, reg)
                return v
        raise KeyError(f"Версия '{version_id}' не найдена.")


def update_version(version_id: str, **fields) -> dict:
    with _registry_lock():
        reg = _read_registry_unlocked()
        for v in reg["versions"]:
            if v["version_id"] == version_id:
                v.update(fields)
                if fields.get("status") == "ready":
                    reg["active_version_id"] = version_id
                _atomic_write_json(REGISTRY_PATH, reg)
                return v
        raise KeyError(f"Версия '{version_id}' не найдена.")


def set_active_version(version_id: str) -> dict:
    """Atomically validate & switch active_version_id under the cross-process registry lock."""
    with _registry_lock():
        reg = _read_registry_unlocked()
        for v in reg["versions"]:
            if v["version_id"] == version_id:
                if v.get("status") != "ready":
                    raise ValueError(
                        f"Версия '{version_id}' имеет статус '{v.get('status')}'. "
                        f"Активировать можно только 'ready'."
                    )
                reg["active_version_id"] = version_id
                _atomic_write_json(REGISTRY_PATH, reg)
                return v
        raise KeyError(f"Версия '{version_id}' не найдена.")


def find_active_job(version_id: str) -> dict | None:
    """Return an already-queued or running job for `version_id` if one exists."""
    reg = load_registry()
    for j in reversed(reg["jobs"]):
        if j["version_id"] == version_id and j["status"] in ("queued", "running"):
            return j
    return None


def create_job(version_id: str, train_mode: str) -> dict:
    with _registry_lock():
        reg = _read_registry_unlocked()
        job = {
            "job_id": f"job_{uuid.uuid4().hex[:10]}",
            "version_id": version_id,
            "train_mode": train_mode,
            "status": "queued",
            "step": "В очереди RabbitMQ",
            "progress_pct": 0,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "error": None,
            "metrics": {},
        }
        reg["jobs"].append(job)
        _atomic_write_json(REGISTRY_PATH, reg)
        return job


def update_job(job_id: str, **fields) -> dict | None:
    with _registry_lock():
        reg = _read_registry_unlocked()
        for j in reg["jobs"]:
            if j["job_id"] == job_id:
                j.update(fields)
                j["updated_at"] = _utc_now()
                _atomic_write_json(REGISTRY_PATH, reg)
                return j
        return None


def get_job(job_id: str) -> dict | None:
    reg = load_registry()
    for j in reg["jobs"]:
        if j["job_id"] == job_id:
            return j
    return None
