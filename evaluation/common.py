"""Offline benchmark isolation, timing and artifact helpers."""

import json
import os
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


def save(name, result):
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def summary(samples):
    ordered = sorted(samples)
    return {
        "n": len(samples), "mean_ms": mean(samples), "median_ms": median(samples),
        "p95_ms": ordered[ceil(0.95 * len(samples)) - 1]
    }


@contextmanager
def isolated():
    """Run in a fresh process so cached clients never point at user data."""
    with TemporaryDirectory() as directory, patch.dict(os.environ, {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1"
    }):
        from app.config import settings
        from app.storage.database import initialize_database
        from app.rag.vector_store import get_qdrant_client, initialize_collection

        if get_qdrant_client.cache_info().currsize:
            raise RuntimeError("Run benchmarks in a fresh Python process.")
        root = Path(directory)
        paths = {name: root / name for name in (
            "QDRANT_PATH", "DOCUMENTS_DIR", "IMAGES_DIR", "TABLES_DIR", "REPORTS_DIR"
        )}
        paths.update(DATABASE_PATH=root / "runs.db", CHECKPOINT_DB_PATH=root / "checkpoints.db")
        with patch.multiple(settings, **paths):
            settings.create_directories()
            initialize_database()
            try:
                yield root
            finally:
                if get_qdrant_client.cache_info().currsize:
                    get_qdrant_client().close()
                get_qdrant_client.cache_clear()
                initialize_collection.cache_clear()
