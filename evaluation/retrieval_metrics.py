"""
Page-level retrieval metrics for the document benchmark.

Gold labels are PDF page numbers. A retrieved chunk is *relevant* when its
page is one of the question's gold pages. Definitions (k = cut-off):

* Recall@k     = distinct gold pages covered by the top-k chunks / |gold pages|
* Precision@k  = relevant chunks in the top k / k   (always divided by k)
* Hit@k        = 1 if any of the top-k chunks is relevant, else 0
* MRR          = 1 / rank of the first relevant chunk (0 if none in the list)
* nDCG@k       = binary gain, credited once per gold page (a second chunk from
                 an already-credited page adds nothing), discounted by
                 log2(rank + 1); ideal DCG assumes min(k, |gold pages|) hits.
                 Bounded in [0, 1].
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence

K_VALUES = (1, 3, 5, 10)


def _pages(ranked: Sequence[Dict[str, Any]]) -> List[Optional[int]]:
    pages = []
    for chunk in ranked:
        page = chunk.get("page")
        pages.append(int(page) if isinstance(page, (int, float)) else None)
    return pages


def first_relevant_rank(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int]) -> Optional[int]:
    gold = set(gold_pages)
    for rank, page in enumerate(_pages(ranked), start=1):
        if page in gold:
            return rank
    return None


def recall_at_k(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int], k: int) -> float:
    gold = set(gold_pages)
    if not gold:
        return 0.0
    covered = {page for page in _pages(ranked)[:k] if page in gold}
    return len(covered) / len(gold)


def precision_at_k(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int], k: int) -> float:
    gold = set(gold_pages)
    hits = sum(1 for page in _pages(ranked)[:k] if page in gold)
    return hits / k


def hit_at_k(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int], k: int) -> float:
    gold = set(gold_pages)
    return 1.0 if any(page in gold for page in _pages(ranked)[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int]) -> float:
    rank = first_relevant_rank(ranked, gold_pages)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(ranked: Sequence[Dict[str, Any]], gold_pages: Iterable[int], k: int) -> float:
    gold = set(gold_pages)
    if not gold:
        return 0.0
    credited: set[int] = set()
    dcg = 0.0
    for rank, page in enumerate(_pages(ranked)[:k], start=1):
        if page in gold and page not in credited:
            credited.add(page)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal else 0.0


def question_metrics(ranked: Sequence[Dict[str, Any]], gold_pages: Sequence[int]) -> Dict[str, Any]:
    """All metrics for one question's ranked list."""
    metrics: Dict[str, Any] = {
        "mrr": reciprocal_rank(ranked, gold_pages),
        "first_relevant_rank": first_relevant_rank(ranked, gold_pages),
    }
    for k in K_VALUES:
        metrics[f"recall@{k}"] = recall_at_k(ranked, gold_pages, k)
        metrics[f"precision@{k}"] = precision_at_k(ranked, gold_pages, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, gold_pages, k)
        metrics[f"hit@{k}"] = hit_at_k(ranked, gold_pages, k)
    return metrics


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: Sequence[float],
    iterations: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean (questions resampled)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iterations)
    )
    low = means[int((alpha / 2) * iterations)]
    high = means[min(iterations - 1, int((1 - alpha / 2) * iterations))]
    return (low, high)


def paired_bootstrap_delta(
    a: Sequence[float],
    b: Sequence[float],
    iterations: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean difference (a - b) over the same questions, with a paired
    percentile bootstrap confidence interval."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must have the same, non-zero length")
    diffs = [x - y for x, y in zip(a, b)]
    low, high = bootstrap_ci(diffs, iterations=iterations, seed=seed, alpha=alpha)
    return (mean(diffs), low, high)
