from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from backend.db.database import supabase
from src.services.github_rag.embedding_provider import create_embedding_provider


EMBEDDING_MODEL = os.getenv(
    "PGVECTOR_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()
EMBEDDING_DIMENSION = int(os.getenv("PGVECTOR_EMBEDDING_DIMENSION", "384"))
BATCH_SIZE = max(1, int(os.getenv("PGVECTOR_EMBEDDING_BATCH_SIZE", "32")))
PGVECTOR_ENABLED = os.getenv("PGVECTOR_ENABLED", "true").strip().lower() in {
    "1", "true", "yes", "on"
}


@lru_cache(maxsize=1)
def get_embedding_provider():
    """Reuse the application's existing local/remote embedding provider."""
    return create_embedding_provider()


def _as_float32_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2-D embeddings, got shape={matrix.shape}")
    return matrix


def _validate_embeddings(matrix: np.ndarray, expected_rows: int) -> np.ndarray:
    if matrix.shape[0] != expected_rows:
        raise ValueError(
            f"Embedding count mismatch: expected {expected_rows}, got {matrix.shape[0]}"
        )
    if matrix.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Embedding dimension mismatch: expected {EMBEDDING_DIMENSION}, got {matrix.shape[1]}"
        )

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    return matrix.astype(np.float32, copy=False)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Generate normalized embeddings using the existing provider abstraction."""
    cleaned = [str(text or "").strip() for text in texts]
    if not cleaned:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    provider = get_embedding_provider()
    matrix = _as_float32_matrix(provider.embed(cleaned))
    return _validate_embeddings(matrix, len(cleaned))


def embed_text_batches(texts: Sequence[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Embed a large sequence in bounded batches."""
    cleaned = [str(text or "").strip() for text in texts]
    if not cleaned:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    pieces: List[np.ndarray] = []
    for start in range(0, len(cleaned), max(1, int(batch_size))):
        pieces.append(embed_texts(cleaned[start : start + batch_size]))
    return np.vstack(pieces)


def store_chunk_embeddings(
    chunk_rows: Sequence[Dict[str, Any]],
    batch_size: int = BATCH_SIZE,
) -> int:
    """Generate and persist embeddings for existing document_chunks rows.

    Embeddings are written by the existing chunk UUID rather than upserting the
    entire document_chunks row. This prevents document_id/chunk_index unique
    constraints from causing duplicate-row conflicts during backfill.
    """
    if not PGVECTOR_ENABLED or not chunk_rows:
        return 0

    valid_rows = [
        row
        for row in chunk_rows
        if row.get("id") and str(row.get("content") or "").strip()
    ]

    if not valid_rows:
        return 0

    count = 0
    batch_size = max(1, int(batch_size))

    for start in range(0, len(valid_rows), batch_size):
        batch = valid_rows[start : start + batch_size]

        embeddings = embed_texts(
            [str(row["content"]) for row in batch]
        )

        # One upsert per batch (keyed by the existing chunk UUID) instead of
        # one UPDATE request per chunk. The full row is sent so the upsert
        # only ever updates existing rows and never violates NOT NULL or
        # (document_id, chunk_index) constraints.
        payload = [
            {
                "id": str(row["id"]),
                "document_id": row.get("document_id"),
                "chunk_index": row.get("chunk_index"),
                "content": row.get("content"),
                "page": row.get("page"),
                "embedding": embedding.astype(float).tolist(),
                "embedding_model": EMBEDDING_MODEL,
            }
            for row, embedding in zip(batch, embeddings)
        ]

        response = (
            supabase
            .table("document_chunks")
            .upsert(payload, on_conflict="id")
            .execute()
        )

        written = len(response.data or [])
        if written != len(payload):
            raise RuntimeError(
                f"Embedding upsert wrote {written} of {len(payload)} chunks."
            )

        count += written

    return count


def search_document_chunks(
    query: str,
    document_ids: Sequence[str] | None = None,
    match_count: int = 40,
    match_threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """Search persistent document chunk embeddings through the Postgres RPC."""
    if not PGVECTOR_ENABLED:
        return []

    question = str(query or "").strip()
    if not question:
        return []

    query_embedding = embed_texts([question])[0]
    ids = [str(value) for value in (document_ids or []) if value]

    payload = {
        "query_embedding": query_embedding.astype(float).tolist(),
        "match_threshold": float(match_threshold),
        "match_count": max(1, min(int(match_count), 200)),
        "filter_document_ids": ids or None,
    }

    response = supabase.rpc("match_document_chunks", payload).execute()
    return response.data or []


def backfill_missing_embeddings(
    document_ids: Sequence[str] | None = None,
    batch_size: int = BATCH_SIZE,
    force: bool = False,
) -> int:
    """Populate embeddings for existing document chunks."""
    query = supabase.table("document_chunks").select(
        "id,document_id,chunk_index,content,page"
    )

    ids = [str(value) for value in (document_ids or []) if value]
    if ids:
        # document_id is text in the current schema.
        query = query.in_("document_id", ids)

    if not force:
        query = query.is_("embedding", "null")

    rows = query.order("document_id").order("chunk_index").execute().data or []
    return store_chunk_embeddings(rows, batch_size=batch_size)
