from __future__ import annotations

import argparse

from dotenv import load_dotenv

# Load .env before importing services: they read settings (Supabase
# credentials, PGVECTOR_ENABLED, EMBEDDING_MODE) at import time.
load_dotenv()

from backend.services.pgvector_service import backfill_missing_embeddings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill pgvector embeddings for existing Bujha AI document chunks."
    )
    parser.add_argument(
        "--document-id",
        action="append",
        dest="document_ids",
        help="Backfill only the specified document ID. Repeat for multiple IDs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate embeddings even when an embedding already exists.",
    )
    args = parser.parse_args()

    count = backfill_missing_embeddings(
        document_ids=args.document_ids,
        batch_size=max(1, args.batch_size),
        force=args.force,
    )

    print(f"Backfilled {count} document chunk embeddings.")


if __name__ == "__main__":
    main()
