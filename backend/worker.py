"""
RabbitMQ ML Worker.

Consumes retraining tasks from durable `retrain_queue` (prefetch_count=1 so heavy ML
jobs run strictly sequentially without OOM).

Runs `run_retrain_job` in a worker thread while the pika I/O thread keeps pumping
`conn.process_data_events(time_limit=1)` so AMQP heartbeats are ALWAYS answered
during long (3-15 min) full retraining runs and messages never time out / redeliver.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import pika

from backend.config import RABBITMQ_URL, RETRAIN_QUEUE
from backend.retrain_runner import run_retrain_job
from backend.storage import load_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ml-worker] %(levelname)s %(message)s",
)
log = logging.getLogger("ml-worker")


def _connect_with_retry(max_wait_sec: int = 120) -> pika.BlockingConnection:
    deadline = time.time() + max_wait_sec
    attempt = 0
    while True:
        attempt += 1
        try:
            params = pika.URLParameters(RABBITMQ_URL)
            params.heartbeat = 60
            params.blocked_connection_timeout = 300
            conn = pika.BlockingConnection(params)
            log.info("Connected to RabbitMQ on attempt %d", attempt)
            return conn
        except Exception as exc:
            if time.time() >= deadline:
                raise RuntimeError(f"Could not connect to RabbitMQ within {max_wait_sec}s: {exc}") from exc
            log.warning("RabbitMQ not ready yet (%s). Retrying in 3s...", exc)
            time.sleep(3)


def _run_job_with_heartbeats(conn: pika.BlockingConnection, job_id: str, version_id: str, train_mode: str) -> None:
    result: dict[str, object] = {"metrics": None, "error": None}

    def _target() -> None:
        try:
            result["metrics"] = run_retrain_job(job_id=job_id, version_id=version_id, train_mode=train_mode)
        except Exception as exc:
            result["error"] = exc
            log.exception("Failed running job_id=%s version_id=%s", job_id, version_id)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    while t.is_alive():
        conn.process_data_events(time_limit=1)
        t.join(timeout=0.5)

    if result["error"] is None:
        log.info("Finished job_id=%s -> metrics=%s", job_id, result["metrics"])


def _make_callback(conn: pika.BlockingConnection):
    def _handle_message(ch, method, properties, body: bytes) -> None:
        try:
            payload = json.loads(body.decode("utf-8"))
            job_id = payload["job_id"]
            version_id = payload["version_id"]
            train_mode = payload.get("train_mode", "fast")
            log.info("Starting job_id=%s version_id=%s train_mode=%s", job_id, version_id, train_mode)
            _run_job_with_heartbeats(conn, job_id=job_id, version_id=version_id, train_mode=train_mode)
        except Exception:
            log.exception("Failed parsing/handling message: %r", body)
        finally:
            if ch.is_open:
                ch.basic_ack(delivery_tag=method.delivery_tag)

    return _handle_message


def main() -> None:
    # Ensure baseline version is seeded in registry on startup
    load_registry()

    while True:
        conn = None
        try:
            conn = _connect_with_retry()
            channel = conn.channel()
            channel.queue_declare(queue=RETRAIN_QUEUE, durable=True)
            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(queue=RETRAIN_QUEUE, on_message_callback=_make_callback(conn))
            log.info("Waiting for retraining jobs on queue '%s'...", RETRAIN_QUEUE)
            channel.start_consuming()
        except KeyboardInterrupt:
            log.info("Shutting down ML worker...")
            break
        except Exception as exc:
            log.error("Worker connection interrupted: %s. Reconnecting in 5s...", exc)
            time.sleep(5)
        finally:
            if conn and conn.is_open:
                try:
                    conn.close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
