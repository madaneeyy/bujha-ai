import math

import pytest

from evaluation.retrieval_metrics import (
    bootstrap_ci,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    paired_bootstrap_delta,
    precision_at_k,
    question_metrics,
    recall_at_k,
    reciprocal_rank,
)


def ranked(*pages):
    return [{"page": page} for page in pages]


GOLD = [4, 7]


def test_first_relevant_rank_and_mrr():
    results = ranked(1, 2, 7, 4)
    assert first_relevant_rank(results, GOLD) == 3
    assert reciprocal_rank(results, GOLD) == pytest.approx(1 / 3)


def test_mrr_is_zero_when_nothing_relevant():
    assert reciprocal_rank(ranked(1, 2, 3), GOLD) == 0.0
    assert first_relevant_rank(ranked(1, 2, 3), GOLD) is None


def test_recall_counts_distinct_gold_pages():
    # Two chunks from page 4 still cover only one of two gold pages.
    assert recall_at_k(ranked(4, 4, 1), GOLD, 3) == 0.5
    assert recall_at_k(ranked(4, 7), GOLD, 2) == 1.0
    assert recall_at_k(ranked(1, 4, 7), GOLD, 1) == 0.0


def test_precision_always_divides_by_k():
    # Only 2 results returned for k=5: precision is 2/5, not 2/2.
    assert precision_at_k(ranked(4, 7), GOLD, 5) == pytest.approx(0.4)


def test_hit_at_k():
    assert hit_at_k(ranked(1, 7), GOLD, 1) == 0.0
    assert hit_at_k(ranked(1, 7), GOLD, 2) == 1.0


def test_ndcg_is_one_for_ideal_ranking():
    assert ndcg_at_k(ranked(4, 7, 1), GOLD, 3) == pytest.approx(1.0)


def test_ndcg_never_exceeds_one_with_duplicate_pages():
    # Several chunks from the same gold page must not push nDCG above 1
    # (an earlier evaluator reported nDCG@5 = 1.2766).
    value = ndcg_at_k(ranked(4, 4, 4, 7, 7), GOLD, 5)
    assert value <= 1.0
    # Page 4 credited at rank 1, page 7 first at rank 4; repeats add nothing.
    expected = (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert value == pytest.approx(expected)


def test_ndcg_penalises_late_hits():
    expected = (1 / math.log2(4)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert ndcg_at_k(ranked(1, 2, 4), GOLD, 3) == pytest.approx(expected)


def test_question_metrics_has_all_cutoffs():
    metrics = question_metrics(ranked(1, 4, 7), GOLD)
    for k in (1, 3, 5, 10):
        for name in ("recall", "precision", "ndcg", "hit"):
            assert f"{name}@{k}" in metrics
    assert metrics["first_relevant_rank"] == 2


def test_bootstrap_ci_is_deterministic_and_contains_mean():
    values = [0.0, 0.5, 1.0, 1.0, 0.25, 0.75]
    first = bootstrap_ci(values, seed=7)
    second = bootstrap_ci(values, seed=7)
    assert first == second
    assert first[0] <= sum(values) / len(values) <= first[1]


def test_paired_delta_of_identical_systems_is_zero():
    values = [0.1, 0.4, 0.9]
    delta, low, high = paired_bootstrap_delta(values, values)
    assert (delta, low, high) == (0.0, 0.0, 0.0)
