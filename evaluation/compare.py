import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from supabase import create_client


def load_benchmark(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in [
            "chunks",
            "data",
            "documents",
            "items",
        ]:
            if isinstance(data.get(key), list):
                return data[key]

        for key, value in data.items():

            if not isinstance(value, list):
                continue

            if not value:
                continue

            if isinstance(value[0], dict):

                if (
                    "content" in value[0]
                    or "chunk_index" in value[0]
                ):
                    return value

    raise ValueError(
        "Could not locate benchmark chunks in JSON."
    )


def normalize_text(text):
    if not text:
        return ""

    return " ".join(
        str(text)
        .lower()
        .split()
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunks",
        required=True,
    )

    args = parser.parse_args()

    # ========================================================
    # Environment
    # ========================================================

    load_dotenv()

    supabase_url = os.getenv(
        "SUPABASE_URL"
    )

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

    # ========================================================
    # Load benchmark
    # ========================================================

    chunks_path = Path(
        args.chunks
    )

    benchmark_chunks = load_benchmark(
        chunks_path
    )

    print()
    print("=" * 70)
    print("BENCHMARK DOCUMENT DISCOVERY")
    print("=" * 70)
    print()

    print(
        f"Benchmark chunks: "
        f"{len(benchmark_chunks)}"
    )

    benchmark_document_ids = sorted(
        {
            str(
                chunk.get("document_id")
            )
            for chunk in benchmark_chunks
            if chunk.get("document_id")
        }
    )

    print()
    print(
        "Benchmark document ID(s):"
    )

    for document_id in benchmark_document_ids:
        print(
            f"  {document_id}"
        )

    # ========================================================
    # Supabase
    # ========================================================

    print()
    print(
        "Connecting to Supabase..."
    )

    supabase = create_client(
        supabase_url,
        supabase_key,
    )

    print(
        "✓ Connected"
    )

    # ========================================================
    # Get database chunks
    # ========================================================

    print()
    print(
        "Loading database chunks..."
    )

    response = (
        supabase
        .table("document_chunks")
        .select(
            "id, document_id, chunk_index, content, page"
        )
        .limit(1000)
        .execute()
    )

    db_chunks = response.data or []

    print(
        f"✓ Retrieved "
        f"{len(db_chunks)} database chunks"
    )

    if not db_chunks:

        raise RuntimeError(
            "No document_chunks found."
        )

    # ========================================================
    # Group by document
    # ========================================================

    documents = defaultdict(list)

    for chunk in db_chunks:

        document_id = chunk.get(
            "document_id"
        )

        if document_id:

            documents[
                str(document_id)
            ].append(
                chunk
            )

    print()
    print(
        f"Database documents discovered: "
        f"{len(documents)}"
    )

    # ========================================================
    # Benchmark content
    # ========================================================

    benchmark_by_index = {}

    for chunk in benchmark_chunks:

        try:

            index = int(
                chunk["chunk_index"]
            )

        except (
            KeyError,
            TypeError,
            ValueError,
        ):

            continue

        benchmark_by_index[index] = (
            normalize_text(
                chunk.get(
                    "content",
                    ""
                )
            )
        )

    # ========================================================
    # Compare each DB document
    # ========================================================

    results = []

    print()
    print("=" * 70)
    print("DOCUMENT MATCH ANALYSIS")
    print("=" * 70)

    for document_id, rows in documents.items():

        db_by_index = {}

        for row in rows:

            try:

                index = int(
                    row["chunk_index"]
                )

            except (
                KeyError,
                TypeError,
                ValueError,
            ):

                continue

            db_by_index[index] = (
                normalize_text(
                    row.get(
                        "content",
                        ""
                    )
                )
            )

        # ----------------------------------------------------
        # Exact chunk-index overlap
        # ----------------------------------------------------

        common_indices = (
            set(
                benchmark_by_index.keys()
            )
            &
            set(
                db_by_index.keys()
            )
        )

        exact_matches = 0

        content_matches = 0

        content_overlap_examples = []

        for index in common_indices:

            benchmark_text = (
                benchmark_by_index[index]
            )

            db_text = (
                db_by_index[index]
            )

            if benchmark_text == db_text:

                exact_matches += 1

            # ------------------------------------------------
            # Partial containment
            # ------------------------------------------------

            elif (
                benchmark_text
                and db_text
                and (
                    benchmark_text in db_text
                    or db_text in benchmark_text
                )
            ):

                content_matches += 1

                if len(
                    content_overlap_examples
                ) < 3:

                    content_overlap_examples.append(
                        index
                    )

        # ----------------------------------------------------
        # Calculate score
        # ----------------------------------------------------

        benchmark_count = len(
            benchmark_by_index
        )

        if benchmark_count:

            exact_ratio = (
                exact_matches
                /
                benchmark_count
            )

            partial_ratio = (
                content_matches
                /
                benchmark_count
            )

        else:

            exact_ratio = 0
            partial_ratio = 0

        result = {
            "document_id": document_id,
            "database_chunk_count": len(rows),
            "index_overlap": len(common_indices),
            "exact_content_matches": exact_matches,
            "partial_content_matches": content_matches,
            "exact_ratio": exact_ratio,
            "partial_ratio": partial_ratio,
        }

        results.append(
            result
        )

    # ========================================================
    # Sort
    # ========================================================

    results.sort(
        key=lambda x: (
            x["exact_content_matches"],
            x["partial_content_matches"],
            x["index_overlap"],
        ),
        reverse=True,
    )

    # ========================================================
    # Print results
    # ========================================================

    for rank, result in enumerate(
        results,
        start=1,
    ):

        print()
        print(
            f"[{rank}] "
            f"{result['document_id']}"
        )

        print(
            f"    DB chunks: "
            f"{result['database_chunk_count']}"
        )

        print(
            f"    Index overlap: "
            f"{result['index_overlap']}"
        )

        print(
            f"    Exact content matches: "
            f"{result['exact_content_matches']}"
        )

        print(
            f"    Partial content matches: "
            f"{result['partial_content_matches']}"
        )

        print(
            f"    Exact match ratio: "
            f"{result['exact_ratio']:.4f}"
        )

    # ========================================================
    # Best candidate
    # ========================================================

    print()
    print("=" * 70)
    print("BEST CANDIDATE")
    print("=" * 70)
    print()

    if not results:

        print(
            "❌ No database documents found."
        )

        return

    best = results[0]

    print(
        f"Document ID:\n"
        f"  {best['document_id']}"
    )

    print()

    print(
        f"Database chunks:\n"
        f"  {best['database_chunk_count']}"
    )

    print()

    print(
        f"Exact content matches:\n"
        f"  {best['exact_content_matches']}"
    )

    print()

    print(
        f"Exact match ratio:\n"
        f"  {best['exact_ratio']:.4f}"
    )

    print()

    # ========================================================
    # Interpretation
    # ========================================================

    if best["exact_content_matches"] > 0:

        print(
            "✓ The benchmark appears to correspond "
            "to a database document."
        )

        print()
        print(
            "We can use this document to build "
            "the pgvector benchmark."
        )

    else:

        print(
            "⚠ No exact content correspondence "
            "was found."
        )

        print()
        print(
            "The benchmark may have been generated "
            "from a different database/project/document."
        )

    print()


if __name__ == "__main__":
    main()