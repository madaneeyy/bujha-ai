import os

os.environ.setdefault("PGVECTOR_ENABLED", "false")
os.environ.setdefault("DENSE_RETRIEVAL_BACKEND", "local")

from evaluation.run_grounding import split_claims  # noqa: E402
from src.services.document_rag.document_retriever import DocumentRetriever  # noqa: E402


# ---------------------------------------------------------------------------
# Grounding: claims and citations
# ---------------------------------------------------------------------------


def test_claims_carry_their_citations_in_all_formats():
    answer = (
        "ViT-Small achieved the best accuracy on CIFAR-100 [4].\n"
        "Calibration was measured with ECE and MCE across datasets【2†L1-L7】【3】.\n"
        "- Robustness used noise and blur corruptions on test images [Evidence 5]."
    )

    claims = split_claims(answer)

    assert [c["cites"] for c in claims] == [[4], [2, 3], [5]]


def test_citation_lists_are_expanded():
    claims = split_claims("Three datasets were compared in the study overall [1, 3].")
    assert claims[0]["cites"] == [1, 3]


def test_headings_short_fragments_and_truncation_notice_are_not_claims():
    answer = (
        "### Key findings\n"
        "**Models**\n"
        "The report compares three vision architectures on three datasets [1].\n"
        "*The answer was cut off because it reached the length limit. Ask again.*"
    )

    claims = split_claims(answer)

    assert len(claims) == 1
    assert claims[0]["cites"] == [1]


def test_uncited_sentences_are_kept_without_citations():
    claims = split_claims("This sentence makes a claim but cites nothing at all here.")
    assert claims == [{"text": "This sentence makes a claim but cites nothing at all here.", "cites": []}]


# ---------------------------------------------------------------------------
# Retriever: ablation switches (lexical only, no models needed)
# ---------------------------------------------------------------------------


CHUNKS = [
    {"chunk_index": 0, "page": 1, "content": "Introduction to vision transformers and convolutional networks."},
    {"chunk_index": 1, "page": 2, "content": "Calibration is measured with expected calibration error (ECE)."},
    {"chunk_index": 2, "page": 3, "content": "Robustness tests apply Gaussian noise and blur corruptions."},
    {"chunk_index": 3, "page": 4, "content": "Results: ViT-Small has the best accuracy on CIFAR-100."},
]

LEXICAL_ONLY = {"dense": False, "reranker": False, "metadata": False, "query_filter": False, "mmr": False}


def test_bm25_only_ranking_follows_bm25_scores():
    retriever = DocumentRetriever(reranker_enabled=False)
    ranked = retriever.retrieve_ranked(
        "Which corruptions were used for robustness?", CHUNKS, k=4,
        components={**LEXICAL_ONLY, "tfidf": False, "query_expansion": False},
    )

    assert ranked[0]["page"] == 3
    assert [r["rank"] for r in ranked] == [1, 2, 3, 4]


def test_retrieve_ranked_returns_exactly_k_in_rank_order():
    retriever = DocumentRetriever(reranker_enabled=False)
    ranked = retriever.retrieve_ranked("calibration error", CHUNKS, k=2, components=LEXICAL_ONLY)

    assert len(ranked) == 2
    assert ranked[0]["page"] == 2
    assert all(not key.startswith("_") for key in ranked[0])


def test_equal_fusion_mode_shares_channel_weights():
    tuned = DocumentRetriever(fusion_mode="tuned")._fusion_weights("factual")
    equal = DocumentRetriever(fusion_mode="equal")._fusion_weights("factual")

    assert tuned["bm25"] != tuned["dense"]
    assert equal["bm25"] == equal["tfidf"] == equal["dense"]
    assert equal["metadata"] == tuned["metadata"]
    assert abs(sum(equal.values()) - sum(tuned.values())) < 1e-9


def test_unknown_fusion_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        DocumentRetriever(fusion_mode="mystery")
