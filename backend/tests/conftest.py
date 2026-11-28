"""Bootstrap for backend API tests.

Runs before any test module import so that `import backend.main` works without the
ML/RabbitMQ stack and never touches the real storage directory.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# backend.main imports pika at module load; the API tests never publish to RabbitMQ.
if "pika" not in sys.modules:
    pika_stub = types.ModuleType("pika")
    pika_stub.URLParameters = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    pika_stub.BlockingConnection = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    pika_stub.BasicProperties = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["pika"] = pika_stub

# Isolate the version registry from ./storage so tests cannot mutate real state.
os.environ.setdefault("STORAGE_DIR", tempfile.mkdtemp(prefix="cashback-test-storage-"))
