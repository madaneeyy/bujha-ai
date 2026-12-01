import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client


DOCUMENT_ID = "32ee9c3813254ab589f67a58f98e41c5"


def main():

    print()
    print("=" * 70)
    print("SUPABASE PGVECTOR DATABASE DIAGNOSTIC")
    print("=" * 70)
    print()

    # ---------------------------------------------------------
    # Load environment
    # ---------------------------------------------------------

    load_dotenv()

    supabase_url = os.getenv("SUPABASE_URL")

    # Your project uses SUPABASE_SECRET_KEY.
    supabase_key = os.getenv(
        "SUPABASE_SECRET_KEY"
    )

    if not supabase_key:
        supabase_key = os.getenv(
            "SUPABASE_SERVICE_ROLE_KEY"
        )

    if not supabase_url:
        raise RuntimeError(
            "SUPABASE_URL is missing."
        )

    if not supabase_key:
        raise RuntimeError(
            "SUPABASE_SECRET_KEY is missing."
        )

    print("✓ Supabase credentials loaded")
    print()

    # ---------------------------------------------------------
    # Show project URL safely
    # ---------------------------------------------------------

    print(
        "Supabase project:"
    )

    print(
        supabase_url
    )

    print()

    # ---------------------------------------------------------
    # Create client
    # ---------------------------------------------------------

    supabase = create_client(
        supabase_url,
        supabase_key,
    )

    print(
        "✓ Supabase client created"
    )

    # =========================================================
    # TEST 1
    # Check documents table
    # =========================================================

    print()
    print("=" * 70)
    print("TEST 1: DOCUMENT")
    print("=" * 70)
    print()

    try:

        response = (
            supabase
            .table("documents")
            .select("*")
            .eq(
                "id",
                DOCUMENT_ID,
            )
            .limit(5)
            .execute()
        )

        documents = response.data or []

        print(
            f"Documents matching ID: "
            f"{len(documents)}"
        )

        if documents:

            print()
            print(
                "✓ Document exists"
            )

            for document in documents:

                print()
                print(
                    "Document:"
                )

                for key, value in document.items():

                    # Avoid printing potentially large
                    # fields.
                    if isinstance(value, str) and len(value) > 300:
                        value = (
                            value[:300]
                            + "..."
                        )

                    print(
                        f"  {key}: {value}"
                    )

        else:

            print()
            print(
                "❌ No document found with this ID."
            )

    except Exception as exc:

        print()
        print(
            "❌ Documents query failed:"
        )

        print(
            exc
        )

    # =========================================================
    # TEST 2
    # Check document_chunks by document_id
    # =========================================================

    print()
    print("=" * 70)
    print("TEST 2: DOCUMENT CHUNKS BY DOCUMENT ID")
    print("=" * 70)
    print()

    try:

        response = (
            supabase
            .table("document_chunks")
            .select(
                "id, document_id, chunk_index, page"
            )
            .eq(
                "document_id",
                DOCUMENT_ID,
            )
            .limit(100)
            .execute()
        )

        chunks = response.data or []

        print(
            f"Chunks matching document ID: "
            f"{len(chunks)}"
        )

        if chunks:

            print()
            print(
                "✓ Chunks found"
            )

            for chunk in chunks[:10]:

                print(
                    f"  id={chunk.get('id')} "
                    f"chunk_index={chunk.get('chunk_index')} "
                    f"page={chunk.get('page')}"
                )

            if len(chunks) > 10:

                print(
                    f"  ... and "
                    f"{len(chunks) - 10} more"
                )

        else:

            print()
            print(
                "❌ No chunks found for this document ID."
            )

    except Exception as exc:

        print()
        print(
            "❌ document_chunks query failed:"
        )

        print(
            exc
        )

    # =========================================================
    # TEST 3
    # Check whether document_chunks table has ANY rows
    # =========================================================

    print()
    print("=" * 70)
    print("TEST 3: ANY DOCUMENT CHUNKS")
    print("=" * 70)
    print()

    try:

        response = (
            supabase
            .table("document_chunks")
            .select(
                "id, document_id, chunk_index, page"
            )
            .limit(10)
            .execute()
        )

        rows = response.data or []

        print(
            f"Rows returned: {len(rows)}"
        )

        if rows:

            print()
            print(
                "✓ document_chunks contains data"
            )

            print()
            print(
                "Sample rows:"
            )

            for row in rows:

                print(
                    f"  id={row.get('id')} "
                    f"document_id={row.get('document_id')} "
                    f"chunk_index={row.get('chunk_index')} "
                    f"page={row.get('page')}"
                )

        else:

            print()
            print(
                "❌ document_chunks appears empty "
                "or inaccessible."
            )

    except Exception as exc:

        print()
        print(
            "❌ Could not query document_chunks:"
        )

        print(
            exc
        )

    # =========================================================
    # TEST 4
    # Check embeddings
    # =========================================================

    print()
    print("=" * 70)
    print("TEST 4: EMBEDDING DATA")
    print("=" * 70)
    print()

    try:

        response = (
            supabase
            .table("document_chunks")
            .select(
                "id, document_id, chunk_index, embedding"
            )
            .limit(5)
            .execute()
        )

        rows = response.data or []

        print(
            f"Rows checked: {len(rows)}"
        )

        if rows:

            for row in rows:

                embedding = row.get(
                    "embedding"
                )

                if embedding is None:

                    status = "❌ NO EMBEDDING"

                else:

                    if isinstance(
                        embedding,
                        list,
                    ):

                        status = (
                            f"✓ embedding dimension "
                            f"{len(embedding)}"
                        )

                    elif isinstance(
                        embedding,
                        str,
                    ):

                        status = (
                            f"✓ embedding stored as "
                            f"string ({len(embedding)} chars)"
                        )

                    else:

                        status = (
                            f"✓ embedding exists "
                            f"({type(embedding).__name__})"
                        )

                print(
                    f"  chunk_index="
                    f"{row.get('chunk_index')} "
                    f"{status}"
                )

        else:

            print(
                "No rows available to inspect."
            )

    except Exception as exc:

        print()
        print(
            "❌ Embedding query failed:"
        )

        print(
            exc
        )

    # =========================================================
    # FINAL
    # =========================================================

    print()
    print("=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()