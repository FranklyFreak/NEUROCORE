"""Reproducible semantic-memory scaling benchmark.

All records created here are explicitly synthetic benchmark fixtures. They are
stored only in a temporary SQLite database and are never application/user data.
The measured operations use the real SQLiteStore and SemanticMemoryService.
"""
from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import tempfile
import time
import tracemalloc
from pathlib import Path

from neurocore.core.events import EventBus
from neurocore.memory.models import MemoryItem
from neurocore.memory.semantic import SemanticMemoryService
from neurocore.storage.sqlite_store import SQLiteStore


MODEL_NAME = "benchmark:deterministic-fixture"


class DeterministicFixtureProvider:
    """Cheap deterministic vectors; no external model or network is involved."""

    model_name = MODEL_NAME
    is_loaded = True

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.query_vector = [1.0] + [0.0] * (dimensions - 1)

    def embed_query(self, text: str) -> list[float]:
        return list(self.query_vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self.query_vector) for _ in texts]


def measure(operation, callback):
    tracemalloc.start()
    started = time.perf_counter()
    value = callback()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, {
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_python_mb": round(peak_bytes / (1024 * 1024), 3),
    }


def seed_fixture(store: SQLiteStore, count: int, dimensions: int,
                 indexed_fraction: float) -> int:
    indexed_count = int(count * indexed_fraction)
    memory_rows = []
    embedding_rows = []
    created_at = "2026-01-01T00:00:00+00:00"
    updated_at = created_at
    for index in range(count):
        memory_id = f"benchmark-memory-{index:08d}"
        content = f"Synthetic semantic benchmark fixture record {index:08d}"
        item = MemoryItem(
            memory_id=memory_id,
            memory_type="semantic",
            content=content,
            source="benchmark:synthetic-fixture",
            created_at=created_at,
            tags=(),
            metadata={},
        )
        digest = SemanticMemoryService._content_hash(item)
        memory_rows.append((
            memory_id, "semantic", content, "benchmark:synthetic-fixture",
            created_at, "[]", "{}",
        ))
        if index < indexed_count:
            vector = [0.0] * dimensions
            vector[index % dimensions] = 1.0
            embedding_rows.append((
                memory_id, MODEL_NAME, digest, dimensions,
                json.dumps(vector, separators=(",", ":"), allow_nan=False),
                updated_at,
            ))

    # Direct SQL is used only to load disposable benchmark fixtures efficiently.
    # The operations under measurement go through the public services.
    with store._lock, store._connection:
        store._connection.executemany(
            """INSERT INTO memories(
                   memory_id,memory_type,content,source,created_at,tags_json,metadata_json
               ) VALUES(?,?,?,?,?,?,?)""",
            memory_rows,
        )
        store._connection.executemany(
            """INSERT INTO memory_embeddings(
                   memory_id,model_name,content_hash,dimensions,vector_json,updated_at
               ) VALUES(?,?,?,?,?,?)""",
            embedding_rows,
        )
    return indexed_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memories", type=int, default=10000)
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--indexed-fraction", type=float, default=0.9)
    args = parser.parse_args()
    if args.memories < 1 or args.dimensions < 1:
        parser.error("--memories and --dimensions must be positive")
    if not 0.0 <= args.indexed_fraction <= 1.0:
        parser.error("--indexed-fraction must be between 0 and 1")

    with tempfile.TemporaryDirectory(prefix="neurocore-semantic-benchmark-") as temp:
        database_path = Path(temp) / "benchmark.sqlite3"
        store = SQLiteStore(database_path)
        try:
            setup_started = time.perf_counter()
            indexed_initial = seed_fixture(
                store, args.memories, args.dimensions, args.indexed_fraction
            )
            setup_ms = (time.perf_counter() - setup_started) * 1000.0
            provider = DeterministicFixtureProvider(args.dimensions)
            service = SemanticMemoryService(store, EventBus(), provider=provider)

            status, status_metrics = measure("status", service.status)
            results, search_metrics = measure(
                "search", lambda: service.search("benchmark query", limit=20)
            )
            indexed_new, indexing_metrics = measure(
                "index_pending", service.index_pending
            )

            report = {
                "benchmark": "semantic-memory-scaling",
                "fixture_notice": "synthetic benchmark fixtures only; not user or product memories",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sqlite": sqlite3.sqlite_version,
                "memories": args.memories,
                "dimensions": args.dimensions,
                "indexed_initial": indexed_initial,
                "pending_initial": args.memories - indexed_initial,
                "setup_ms": round(setup_ms, 3),
                "status": {
                    **status_metrics,
                    "active_memories": status["active_memories"],
                    "current_vectors": status["current_vectors"],
                    "pending_vectors": status["pending_vectors"],
                },
                "search": {
                    **search_metrics,
                    "result_count": len(results),
                },
                "index_pending": {
                    **indexing_metrics,
                    "indexed_count": indexed_new,
                },
                "database_bytes": database_path.stat().st_size,
            }
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
            if status["active_memories"] != args.memories:
                raise RuntimeError("Benchmark fixture count mismatch in status()")
            if status["pending_vectors"] != args.memories - indexed_initial:
                raise RuntimeError("Benchmark pending-vector count mismatch")
            if indexed_new != args.memories - indexed_initial:
                raise RuntimeError("index_pending() did not index every pending fixture")
            if len(results) > 20:
                raise RuntimeError("search() exceeded requested result limit")
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
