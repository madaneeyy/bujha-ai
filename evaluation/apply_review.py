"""
Apply human review decisions from benchmark_v2_review.csv to benchmark_v2.json.

For each row of the review sheet:
* decision "verified" -> status "verified" (optionally with corrected gold
  pages and/or query type);
* decision "rejected" -> status "rejected" (kept in the file, never evaluated);
* empty decision      -> stays "draft" (not evaluated).

Usage:
    python -m evaluation.apply_review            # dry run: show what would change
    python -m evaluation.apply_review --write    # update benchmark_v2.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

DATASETS = Path(__file__).resolve().parent / "datasets"
BENCHMARK = DATASETS / "benchmark_v2.json"
REVIEW = DATASETS / "benchmark_v2_review.csv"
TYPES = {"overview", "factual", "methodology", "comparison", "limitation"}


def _pages(text: str) -> list[int]:
    return sorted({int(part) for part in text.replace(",", " ").split() if part.strip()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the updated benchmark file")
    parser.add_argument("--review", type=Path, default=REVIEW,
                        help="review CSV (default: benchmark_v2_review.csv)")
    parser.add_argument("--reviewer", default="human",
                        help='who made the decisions, recorded per question (e.g. "human", '
                             '"independent LLM review")')
    args = parser.parse_args()

    bench = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in bench["questions"]}
    page_counts = {
        name: max(c["page"] for c in json.loads((DATASETS / name).read_text(encoding="utf-8"))["chunks"] if c["page"])
        for name in bench["documents"]
    }

    changes, errors = Counter(), []
    with open(args.review, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = row["id"].strip()
            q = by_id.get(qid)
            if q is None:
                errors.append(f"{qid}: not in benchmark")
                continue
            decision = (
                row.get("decision (verified/rejected)") or row.get("decision") or ""
            ).strip().lower()
            if not decision:
                continue
            if decision not in {"verified", "rejected"}:
                errors.append(f"{qid}: unknown decision '{decision}'")
                continue

            if decision == "verified":
                corrected_pages = (row.get("corrected_gold_pages") or "").strip()
                if corrected_pages:
                    pages = _pages(corrected_pages)
                    limit = page_counts[q["document"]]
                    if not pages or any(p < 1 or p > limit for p in pages):
                        errors.append(f"{qid}: invalid corrected pages '{corrected_pages}' (document has {limit})")
                        continue
                    q["gold_pages_drafted"] = q["gold_pages"]
                    q["gold_pages"] = pages
                corrected_type = (row.get("corrected_query_type") or "").strip().lower()
                if corrected_type:
                    if corrected_type not in TYPES:
                        errors.append(f"{qid}: unknown query type '{corrected_type}'")
                        continue
                    q["query_type_drafted"] = q["query_type"]
                    q["query_type"] = corrected_type

            q["status"] = decision
            q["review"] = {
                "date": date.today().isoformat(),
                "reviewer": args.reviewer,
                "comment": (row.get("comment") or "").strip(),
            }
            changes[decision] += 1

    statuses = Counter(q["status"] for q in bench["questions"])
    print(f"decisions applied: {dict(changes)} | resulting statuses: {dict(statuses)}")
    for error in errors:
        print("ERROR", error)
    if errors:
        raise SystemExit("Fix the errors above; nothing was written.")
    if args.write:
        if statuses.get("draft", 0) == 0:
            bench["version"] = "2.0"
        BENCHMARK.write_text(json.dumps(bench, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"written {BENCHMARK.name}")
    else:
        print("dry run - use --write to save")


if __name__ == "__main__":
    main()
