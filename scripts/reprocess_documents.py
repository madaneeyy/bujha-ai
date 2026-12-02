"""
Re-extract and re-chunk stored documents with the current ingestion code.

Run after improving extraction/chunking so that existing documents get the
same data quality as new uploads. For each document the original file is
downloaded from Supabase Storage, extracted, chunked, and its chunks and
pgvector embeddings are replaced. A data-quality report (before/after) is
printed for every document.

Safety:
* --dry-run (default when neither --apply nor --all-apply is given) only
  reports what would change; nothing is written.
* If writing the new chunks fails, the previous chunks are restored.

Examples:
    python -m scripts.reprocess_documents --document-id <id>            # dry run
    python -m scripts.reprocess_documents --document-id <id> --apply
    python -m scripts.reprocess_documents --all --apply
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from typing import Any, Dict, List

from dotenv import load_dotenv

# Settings are read at import time by the services below.
load_dotenv()

from backend.db.database import supabase  # noqa: E402
from backend.services.document_chunk_service import create_document_chunks  # noqa: E402
from backend.services.pgvector_service import store_chunk_embeddings  # noqa: E402
from src.services.document_rag.document_chunker import UploadedDocumentChunker  # noqa: E402
from src.services.document_rag.document_service import DocumentService  # noqa: E402
from src.services.document_rag.text_quality import chunk_quality_report  # noqa: E402

BUCKET = "documents"

# Same settings as production uploads (backend/main.py, arXiv ingestion).
CHUNKER = dict(target_chars=1000, max_chars=1600, overlap_chars=180, min_chunk_chars=20)

REPORT_KEYS = [
    "chunks",
    "chars_median",
    "pct_with_repeated_text",
    "pct_starting_mid_sentence",
    "pct_with_ligature_artifacts",
    "pct_with_hyphenation_breaks",
]


def _stored_chunks(document_id: str) -> List[Dict[str, Any]]:
    return (
        supabase.table("document_chunks")
        .select("id,document_id,chunk_index,content,page")
        .eq("document_id", document_id)
        .order("chunk_index")
        .execute()
        .data
        or []
    )


def _delete_chunks(document_id: str) -> None:
    supabase.table("document_chunks").delete().eq("document_id", document_id).execute()


def _restore(document_id: str, old_rows: List[Dict[str, Any]]) -> None:
    """Put the previous chunks back after a failed replacement."""
    _delete_chunks(document_id)
    rows = [
        {key: row[key] for key in ("id", "document_id", "chunk_index", "content", "page")}
        for row in old_rows
    ]
    if rows:
        inserted = supabase.table("document_chunks").insert(rows).execute().data or []
        try:
            store_chunk_embeddings(inserted)
        except Exception as exc:  # embeddings can be backfilled later
            print(f"    warning: restored chunks but not embeddings: {exc}")


def reprocess(document: Dict[str, Any], apply: bool) -> Dict[str, Any]:
    document_id = document["id"]
    filename = document.get("filename") or f"{document_id}.pdf"
    content_type = document.get("content_type") or mimetypes.guess_type(filename)[0] or ""

    old_rows = _stored_chunks(document_id)
    raw = supabase.storage.from_(BUCKET).download(document["storage_path"])

    extracted = DocumentService.extract(filename=filename, raw_bytes=raw, content_type=content_type)
    extracted["document_id"] = document_id
    new_chunks = UploadedDocumentChunker(**CHUNKER).chunk_documents([extracted])
    if not new_chunks:
        raise ValueError("the new chunker produced no chunks")

    before, after = chunk_quality_report(old_rows), chunk_quality_report(new_chunks)
    result = {"document_id": document_id, "filename": filename, "before": before, "after": after,
              "applied": False}

    if apply:
        _delete_chunks(document_id)
        try:
            create_document_chunks(document_id=document_id, chunks=new_chunks)
        except Exception:
            _restore(document_id, old_rows)
            raise
        supabase.table("documents").update(
            {"characters": extracted.get("characters")}
        ).eq("id", document_id).execute()
        result["applied"] = True

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--document-id", action="append", dest="document_ids")
    target.add_argument("--all", action="store_true", help="every document in the database")
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    parser.add_argument("--json", dest="json_path", help="also write the report to this file")
    args = parser.parse_args()

    query = supabase.table("documents").select("id,filename,storage_path,content_type")
    if args.document_ids:
        query = query.in_("id", args.document_ids)
    documents = query.execute().data or []

    print(f"{'APPLYING' if args.apply else 'DRY RUN'}: {len(documents)} document(s)\n")
    report = []
    for document in documents:
        try:
            result = reprocess(document, apply=args.apply)
        except Exception as exc:
            print(f"- {document.get('filename')} ({document['id']}): FAILED - {type(exc).__name__}: {exc}\n")
            report.append({"document_id": document["id"], "error": str(exc)})
            continue

        report.append(result)
        print(f"- {result['filename']} ({result['document_id']}){'  [applied]' if result['applied'] else ''}")
        print(f"    {'metric':30s} {'before':>8s} {'after':>8s}")
        for key in REPORT_KEYS:
            print(f"    {key:30s} {result['before'].get(key)!s:>8s} {result['after'].get(key)!s:>8s}")
        print()

    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
