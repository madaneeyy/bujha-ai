import argparse
import json
import os
import re
from collections import defaultdict

from dotenv import load_dotenv
from supabase import create_client


def normalize(text):
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def load_chunks(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data, "list"
    if isinstance(data, dict) and isinstance(data.get("chunks"), list):
        return data["chunks"], "wrapped"
    raise ValueError("Expected a JSON list or an object containing a 'chunks' list.")


def main():
    parser = argparse.ArgumentParser(
        description="Map benchmark chunks to real Supabase document_chunks UUIDs."
    )
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    print("=" * 70)
    print("PGVECTOR BENCHMARK PREPARATION — AUTO DOCUMENT MATCH")
    print("=" * 70)

    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")

    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_SECRET_KEY "
            "(SUPABASE_SERVICE_ROLE_KEY is also accepted)."
        )

    print("\nLoading benchmark JSON...")
    benchmark_chunks, structure = load_chunks(args.chunks)
    print(f"✓ Loaded {len(benchmark_chunks)} chunks")

    if structure == "wrapped":
        print("✓ Detected wrapped structure: object['chunks']")

    required = {"chunk_index", "content", "page", "document_id"}
    missing = []
    for i, chunk in enumerate(benchmark_chunks):
        absent = required - set(chunk.keys())
        if absent:
            missing.append((i, sorted(absent)))

    if missing:
        raise RuntimeError(f"Missing required fields: {missing[:5]}")

    benchmark_ids = sorted(set(str(c["document_id"]) for c in benchmark_chunks))
    print("\nBenchmark document ID(s):")
    for doc_id in benchmark_ids:
        print(f"  {doc_id}")

    print("\nConnecting to Supabase...")
    supabase = create_client(url, key)
    print("✓ Connected")

    # The diagnostic already established that the database contains the
    # matching 84-chunk document. We still discover it automatically here,
    # rather than hard-coding its UUID.
    print("\nLoading database chunks...")
    response = (
        supabase.table("document_chunks")
        .select("id, document_id, chunk_index, content, page")
        .limit(5000)
        .execute()
    )
    db_chunks = response.data or []
    print(f"✓ Retrieved {len(db_chunks)} database chunks")

    if not db_chunks:
        raise RuntimeError("Supabase returned zero document_chunks.")

    grouped = defaultdict(list)
    for row in db_chunks:
        grouped[str(row["document_id"])].append(row)

    benchmark_by_index = {
        int(c["chunk_index"]): normalize(c["content"]) for c in benchmark_chunks
    }

    print("\n" + "=" * 70)
    print("FINDING EXACT DATABASE DOCUMENT")
    print("=" * 70)

    candidates = []

    for doc_id, rows in grouped.items():
        by_index = {}
        for row in rows:
            try:
                by_index[int(row["chunk_index"])] = row
            except (TypeError, ValueError):
                continue

        overlap = set(benchmark_by_index) & set(by_index)

        exact = 0
        partial = 0

        for idx in overlap:
            b = benchmark_by_index[idx]
            d = normalize(by_index[idx].get("content"))
            if b == d:
                exact += 1
            elif b and d and (b in d or d in b):
                partial += 1

        ratio = exact / len(benchmark_chunks) if benchmark_chunks else 0.0

        candidates.append(
            {
                "document_id": doc_id,
                "rows": rows,
                "by_index": by_index,
                "overlap": len(overlap),
                "exact": exact,
                "partial": partial,
                "ratio": ratio,
            }
        )

    candidates.sort(
        key=lambda x: (x["exact"], x["partial"], x["overlap"], len(x["rows"])),
        reverse=True,
    )

    for i, c in enumerate(candidates[:10], 1):
        print(f"\n[{i}] {c['document_id']}")
        print(f"    DB chunks: {len(c['rows'])}")
        print(f"    Index overlap: {c['overlap']}")
        print(f"    Exact content matches: {c['exact']}")
        print(f"    Partial content matches: {c['partial']}")
        print(f"    Exact match ratio: {c['ratio']:.4f}")

    best = candidates[0]

    print("\n" + "=" * 70)
    print("SELECTED DATABASE DOCUMENT")
    print("=" * 70)
    print(f"\nDocument ID: {best['document_id']}")
    print(f"Database chunks: {len(best['rows'])}")
    print(f"Exact content matches: {best['exact']}")
    print(f"Exact match ratio: {best['ratio']:.4f}")

    # Safety gate: for this benchmark we require a perfect one-to-one
    # content/index match before altering the benchmark.
    if best["exact"] != len(benchmark_chunks):
        raise RuntimeError(
            "\nThe best database document is NOT an exact match for the benchmark.\n"
            f"Expected {len(benchmark_chunks)} exact matches, got {best['exact']}.\n"
            "Refusing to create a potentially contaminated pgvector benchmark."
        )

    print("\n✓ 84/84 benchmark chunks exactly match the database.")
    print("✓ Mapping benchmark chunks to real database UUIDs...")

    enriched = []
    for chunk in benchmark_chunks:
        idx = int(chunk["chunk_index"])
        db_row = best["by_index"].get(idx)

        if db_row is None:
            raise RuntimeError(f"No database row found for chunk_index={idx}")

        if normalize(db_row.get("content")) != normalize(chunk["content"]):
            raise RuntimeError(
                f"Content mismatch at chunk_index={idx}; refusing to continue."
            )

        new_chunk = dict(chunk)

        # These fields allow DocumentRetriever's pgvector stage to align
        # returned database UUIDs with the benchmark chunks.
        new_chunk["id"] = str(db_row["id"])
        new_chunk["chunk_id"] = str(db_row["id"])
        new_chunk["database_document_id"] = str(db_row["document_id"])

        # Keep the benchmark's original document_id for provenance.
        enriched.append(new_chunk)

    if structure == "wrapped":
        with open(args.chunks, "r", encoding="utf-8") as f:
            original = json.load(f)
        original["chunks"] = enriched
        output_data = original
    else:
        output_data = enriched

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Wrote: {args.output}")
    print("\nSample mapping:")
    for chunk in enriched[:3]:
        print(
            f"  chunk_index={chunk['chunk_index']} "
            f"-> id={chunk['id']}"
        )

    print("\n" + "=" * 70)
    print("READY FOR REAL PGVECTOR BENCHMARK")
    print("=" * 70)
    print(
        "\nThe output contains the original 84 chunks plus the real Supabase "
        "chunk UUIDs required for pgvector result alignment."
    )


if __name__ == "__main__":
    main()