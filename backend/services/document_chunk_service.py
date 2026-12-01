from typing import Any

from backend.db.database import supabase
from backend.services.pgvector_service import store_chunk_embeddings, PGVECTOR_ENABLED


def create_document_chunks(
    document_id: str,
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    rows = []

    for index, chunk in enumerate(chunks):
        content = str(
            chunk.get("content")
            or chunk.get("raw_content")
            or ""
        ).strip()

        if not content:
            continue

        rows.append(
            {
                "document_id": document_id,
                "chunk_index": index,
                "content": content,
                "page": chunk.get("page"),
            }
        )

    if not rows:
        return []

    response = (
        supabase
        .table("document_chunks")
        .insert(rows)
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Failed to save document chunks."
        )

    inserted = response.data

    if PGVECTOR_ENABLED:
        try:
            store_chunk_embeddings(inserted)
        except Exception as exc:
            # Embeddings are an optimisation for dense retrieval, not a
            # requirement: the retriever falls back to in-memory embeddings
            # when pgvector has no vectors for a document, and
            # scripts/backfill_document_embeddings.py fills them in later.
            # Failing the whole upload here would leave the chunks inserted
            # but the upload reported as an error.
            print(
                "Warning: document chunks were saved but embeddings could "
                f"not be persisted ({type(exc).__name__}: {exc}). "
                "Run scripts/backfill_document_embeddings.py to fill them in."
            )

    return inserted


def get_document_chunks(
    document_id: str,
) -> list[dict[str, Any]]:
    response = (
        supabase
        .table("document_chunks")
        # Never load the pgvector embedding column here: it is only used by
        # the match_document_chunks RPC and would add ~384 floats per chunk.
        .select("id,document_id,chunk_index,content,page,created_at")
        .eq("document_id", document_id)
        .order("chunk_index")
        .execute()
    )

    return response.data or []

def delete_document_chunks(
    document_id: str,
) -> bool:
    response = (
        supabase
        .table("document_chunks")
        .delete()
        .eq("document_id", document_id)
        .execute()
    )

    return True