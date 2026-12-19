"""Local semantic memory indexing and retrieval.

Embeddings are generated only by a real configured model. SQLite remains the
source of truth for memory records; vectors live in a separate index table.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from neurocore.core.events import EventBus, SystemEvent
from neurocore.memory.models import MemoryItem
from neurocore.storage.sqlite_store import SQLiteStore


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingProvider(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedProvider:
    """Lazy FastEmbed adapter. Import/model download happen on first use."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL,
                 cache_dir: Path | None = None, threads: int | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.threads = threads
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "Для семантической памяти не установлен FastEmbed. "
                "Выполни: python -m pip install -e \".[embeddings]\""
            ) from exc
        kwargs = {"model_name": self.model_name}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(self.cache_dir)
        if self.threads is not None:
            kwargs["threads"] = self.threads
        try:
            self._model = TextEmbedding(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось загрузить embedding-модель '{self.model_name}': {exc}"
            ) from exc
        return self._model

    @staticmethod
    def _normalize(vector: Iterable[float]) -> list[float]:
        values = [float(value) for value in vector]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding model returned an empty or non-finite vector")
        norm = math.sqrt(sum(value * value for value in values))
        if norm <= 0.0:
            raise ValueError("Embedding model returned a zero vector")
        return [value / norm for value in values]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = list(model.embed(list(texts)))
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding model returned an unexpected number of vectors")
        return [self._normalize(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        vectors = list(model.embed([text]))
        if len(vectors) != 1:
            raise RuntimeError("Embedding model returned an unexpected query vector count")
        return self._normalize(vectors[0])


@dataclass(frozen=True, slots=True)
class SemanticSearchResult:
    memory: MemoryItem
    score: float


class SemanticMemoryService:
    COMPONENT_ID = "memory.semantic_memory_service"

    def __init__(self, store: SQLiteStore, event_bus: EventBus,
                 provider: EmbeddingProvider | None = None,
                 model_name: str | None = None) -> None:
        self.store = store
        self.event_bus = event_bus
        cache_dir = store.database_path.parent / "embedding_models"
        self.provider = provider or FastEmbedProvider(
            model_name=model_name or DEFAULT_EMBEDDING_MODEL,
            cache_dir=cache_dir,
            threads=4,
        )

    @staticmethod
    def _embedding_text(memory: MemoryItem) -> str:
        parts = [memory.content]
        if memory.tags:
            parts.append("Теги: " + ", ".join(memory.tags))
        parts.append("Тип записи: " + ("эпизодическая" if memory.memory_type == "episodic" else "семантическая"))
        return "\n".join(parts)

    @classmethod
    def _content_hash(cls, memory: MemoryItem) -> str:
        payload = cls._embedding_text(memory).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    SCAN_BATCH_SIZE = 500

    def status(self) -> dict[str, int | str | bool]:
        active_count = self.store.count_active_memories()
        current = 0
        after_memory_id = None
        while True:
            memories = self.store.list_memories_page(
                after_memory_id=after_memory_id, limit=self.SCAN_BATCH_SIZE
            )
            if not memories:
                break
            after_memory_id = memories[-1].memory_id
            hashes = {item.memory_id: self._content_hash(item) for item in memories}
            current += self.store.count_current_embeddings_for_batch(
                self.provider.model_name, hashes
            )
        indexed = self.store.count_embeddings(self.provider.model_name)
        return {
            "model_name": self.provider.model_name,
            "active_memories": active_count,
            "indexed_vectors": indexed,
            "current_vectors": current,
            "pending_vectors": max(0, active_count - current),
            "model_loaded": bool(getattr(self.provider, "is_loaded", False)),
        }

    def index_pending(self, batch_size: int = 32) -> int:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        indexed = 0
        after_memory_id = None
        while True:
            memories = self.store.list_memories_page(
                after_memory_id=after_memory_id, limit=self.SCAN_BATCH_SIZE
            )
            if not memories:
                break
            after_memory_id = memories[-1].memory_id
            hashes = {item.memory_id: self._content_hash(item) for item in memories}
            existing = self.store.current_embedding_hashes_for_batch(
                self.provider.model_name, list(hashes)
            )
            pending = [
                item for item in memories
                if existing.get(item.memory_id) != hashes[item.memory_id]
            ]
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset:offset + batch_size]
                vectors = self.provider.embed_documents(
                    [self._embedding_text(item) for item in batch]
                )
                if len(vectors) != len(batch):
                    raise RuntimeError(
                        "Embedding provider returned an unexpected batch size"
                    )
                self.store.save_embeddings_batch([
                    (
                        item.memory_id, self.provider.model_name,
                        hashes[item.memory_id], vector,
                    )
                    for item, vector in zip(batch, vectors)
                ])
                indexed += len(batch)
        if indexed:
            self.event_bus.publish(SystemEvent.create(
                "memory.semantic_index_updated", self.COMPONENT_ID,
                "Семантический индекс обновлён", {
                    "model": self.provider.model_name, "indexed_count": indexed,
                },
            ))
        return indexed

    def search(self, query: str, limit: int = 20, min_score: float | None = None,
               update_index: bool = False) -> list[SemanticSearchResult]:
        query = query.strip()
        if not query:
            return []
        if limit < 1:
            raise ValueError("limit must be positive")
        if min_score is not None and not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1")
        if update_index:
            self.index_pending()
        query_vector = self.provider.embed_query(query)
        query_vector_array = np.asarray(query_vector, dtype=np.float64)
        if query_vector_array.ndim != 1 or query_vector_array.size == 0:
            raise ValueError("Embedding provider returned an invalid query vector")
        if not np.isfinite(query_vector_array).all():
            raise ValueError("Embedding provider returned a non-finite query vector")
        results: list[SemanticSearchResult] = []
        after_memory_id = None
        while True:
            rows = self.store.list_active_memory_embeddings_page(
                self.provider.model_name,
                after_memory_id=after_memory_id,
                limit=self.SCAN_BATCH_SIZE,
            )
            if not rows:
                break
            after_memory_id = rows[-1]["memory"].memory_id
            for row in rows:
                memory = row["memory"]
                if self._content_hash(memory) != row["content_hash"]:
                    continue
                vector_json = row["vector_json"]
                if (
                    not isinstance(vector_json, str)
                    or not vector_json.startswith("[")
                    or not vector_json.endswith("]")
                ):
                    continue
                vector = np.fromstring(vector_json[1:-1], sep=",", dtype=np.float64)
                if (
                    vector.size != row["dimensions"]
                    or vector.size != query_vector_array.size
                    or not np.isfinite(vector).all()
                ):
                    continue
                score = float(np.dot(query_vector_array, vector))
                if min_score is not None and score < min_score:
                    continue
                candidate = SemanticSearchResult(memory, score)
                candidate_key = (
                    -candidate.score, candidate.memory.created_at,
                    candidate.memory.memory_id,
                )
                if len(results) < limit:
                    results.append(candidate)
                    if len(results) == limit:
                        results.sort(key=lambda item: (
                            -item.score, item.memory.created_at, item.memory.memory_id
                        ))
                elif candidate_key < (
                    -results[-1].score, results[-1].memory.created_at,
                    results[-1].memory.memory_id,
                ):
                    results[-1] = candidate
                    results.sort(key=lambda item: (
                        -item.score, item.memory.created_at, item.memory.memory_id
                    ))
        results.sort(key=lambda item: (
            -item.score, item.memory.created_at, item.memory.memory_id
        ))
        return results
