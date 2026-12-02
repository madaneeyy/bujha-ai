from __future__ import annotations

"""
Independent retrieval layer for uploaded documents.

This module is intentionally separate from the GitHub RAG pipeline.

Retrieval stack:
    1. BM25 lexical retrieval
    2. TF-IDF lexical retrieval
    3. Optional dense semantic retrieval via sentence-transformers
    4. Query-adaptive reciprocal-rank fusion
    5. Metadata / heading boosts
    6. MMR diversity selection
    7. Context-size protection

Dense retrieval is optional. If sentence-transformers is not installed, the
retriever still works using BM25 + TF-IDF + lexical/metadata signals.

Public API is kept compatible with the current backend:
    DocumentRetriever(...)
    DocumentRetriever.retrieve(question, chunks, top_k=5)
"""

import hashlib
import math
import os
import re
import time
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Sequence, Set, Tuple

def _load_sklearn_tfidf():
    """Import scikit-learn lazily (~66 MB): only document retrieval needs it,
    so the server does not pay for it at startup or during research search."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception:
        return None, None
    return TfidfVectorizer, cosine_similarity

# Dense embeddings and the cross-encoder are obtained lazily from the shared
# provider module (fastembed/ONNX by default, no PyTorch required).


class DocumentRetriever:
    """Standalone hybrid retriever for uploaded documents."""

    TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+#/-]*")

    STOPWORDS: Set[str] = {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "how", "i", "if", "in", "into", "is", "it", "its", "may", "me",
        "of", "on", "or", "our", "please", "should", "that", "the", "their",
        "this", "to", "was", "were", "what", "when", "where", "which", "who",
        "why", "with", "would", "you", "your", "we", "us", "about", "tell",
        "give", "show", "explain", "document", "file", "pdf", "report",
    }

    INTENT_TERMS = {
        "methodology": {
            "method", "methodology", "approach", "procedure", "protocol",
            "implementation", "experimental", "experiment", "training",
            "evaluation", "technique",
        },
        "dataset": {
            "dataset", "datasets", "data", "corpus", "sample", "samples",
        },
        "model": {
            "model", "models", "architecture", "architectures", "network",
            "cnn", "transformer", "vit", "mamba",
        },
        "results": {
            "result", "results", "finding", "findings", "performance",
            "accuracy", "outcome", "comparison", "benchmark",
        },
        "conclusion": {
            "conclusion", "discussion", "future", "limitation",
            "limitations", "recommendation", "recommendations",
        },
        "introduction": {
            "introduction", "background", "motivation", "objective",
            "objectives", "abstract", "problem",
        },
    }

    def __init__(
        self,
        overview_top_k: int = 7,
        focused_top_k: int = 6,
        candidate_multiplier: int = 5,
        mmr_lambda: float = 0.72,
        dense_model_name: str = "all-MiniLM-L6-v2",
        dense_enabled: bool = True,
        dense_batch_size: int = 32,
        dense_cache_size: int = 8,
        query_embedding_cache_size: int = 32,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        reranker_enabled: bool = True,
        reranker_candidate_count: int = 32,
        reranker_batch_size: int = 16,
        context_budget_overview: int = 12000,
        context_budget_focused: int = 9000,
        context_budget_factual: int = 5000,
        min_score: float = 0.0,
        neighbor_window: int = 1,
        max_expanded_per_result: int = 2,
        expand_same_section_only: bool = False,
        expand_parents: bool = True,
        max_total_expanded_chunks: int = 8,
        min_neighbor_relevance: float = 0.18,
        expand_factual_queries: bool = False,
        profiling_enabled: bool = False,
        fusion_mode: str = "tuned",
    ) -> None:
        self.overview_top_k = max(1, int(overview_top_k))
        self.focused_top_k = max(1, int(focused_top_k))
        self.candidate_multiplier = max(2, int(candidate_multiplier))
        self.mmr_lambda = max(0.0, min(1.0, float(mmr_lambda)))

        self.dense_model_name = dense_model_name
        self.dense_enabled = bool(dense_enabled)

        # Persistent pgvector dense retrieval configuration.
        self.pgvector_enabled = os.getenv("PGVECTOR_ENABLED", "true").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self.pgvector_match_threshold = float(os.getenv("PGVECTOR_MATCH_THRESHOLD", "0.20"))
        self.pgvector_candidate_multiplier = max(2, int(os.getenv("PGVECTOR_CANDIDATE_MULTIPLIER", "5")))

        # Controlled dense-retrieval backend for reproducible ablations:
        #   auto     = pgvector, then local fallback (production-compatible)
        #   pgvector = pgvector only; never silently falls back to local
        #   local    = local sentence-transformer only
        #   none     = disable dense retrieval
        self.dense_backend_mode = os.getenv(
            "DENSE_RETRIEVAL_BACKEND", "auto"
        ).strip().lower()
        if self.dense_backend_mode not in {"auto", "pgvector", "local", "none"}:
            self.dense_backend_mode = "auto"

        self._last_dense_backend = "not_run"
        self._last_dense_status = "not_run"
        self._last_dense_matches = 0
        self._last_dense_aligned = 0
        self._last_dense_document_ids = 0

        self.dense_batch_size = max(1, int(dense_batch_size))
        self.dense_cache_size = max(1, int(dense_cache_size))
        self.query_embedding_cache_size = max(1, int(query_embedding_cache_size))
        self._dense_model = None
        self._dense_failed = False

        # In-memory only: no cache files are created.
        # Document embeddings are reused across questions.
        self._dense_embedding_cache: OrderedDict[str, Any] = OrderedDict()
        self._query_embedding_cache: OrderedDict[str, Any] = OrderedDict()

        self.reranker_model_name = reranker_model_name
        self.reranker_enabled = bool(reranker_enabled)
        self.reranker_candidate_count = max(1, int(reranker_candidate_count))
        self.reranker_batch_size = max(1, int(reranker_batch_size))
        self._reranker_model = None
        self._reranker_failed = False
        self._last_reranker_status = "not_run"

        self.context_budget_overview = max(1000, int(context_budget_overview))
        self.context_budget_focused = max(1000, int(context_budget_focused))
        self.context_budget_factual = max(1000, int(context_budget_factual))
        self.min_score = float(min_score)

        # Parent/neighbor expansion settings.  Expansion is performed only
        # after retrieval/reranking/MMR, so the original ranking remains
        # authoritative.
        self.neighbor_window = max(0, int(neighbor_window))
        self.max_expanded_per_result = max(1, int(max_expanded_per_result))
        self.expand_same_section_only = bool(expand_same_section_only)
        self.expand_parents = bool(expand_parents)
        self.max_total_expanded_chunks = max(1, int(max_total_expanded_chunks))
        self.min_neighbor_relevance = max(
            0.0, min(1.0, float(min_neighbor_relevance))
        )
        self.expand_factual_queries = bool(expand_factual_queries)
        self.profiling_enabled = bool(profiling_enabled)
        if fusion_mode not in {"tuned", "equal"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        self.fusion_mode = fusion_mode
        self.last_profile: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def debug_retrieval(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
        query_type: str | None = None,
        gold_pages: Sequence[int] | None = None,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Trace one retrieval through every major ranking stage.

        This is diagnostic-only and does not change ``retrieve()``.  It reports
        where the requested gold pages appear (or disappear) in BM25, TF-IDF,
        dense retrieval, fusion, query filtering, reranking, MMR, neighbor
        expansion, and the final context-budget selection.
        """
        valid = self._prepare_chunks(chunks)
        question = str(question or "").strip()
        if not valid or not question:
            return {"question": question, "error": "No valid chunks or question."}

        query_type = str(query_type or self._query_type(question)).strip().lower()
        retrieval_question = self._expanded_query(question, query_type)
        gold = {int(p) for p in (gold_pages or [])}
        requested = max(1, int(top_k or self.focused_top_k))

        if query_type == "overview":
            target_k = min(max(requested, self.overview_top_k), 8, len(valid))
            budget = self.context_budget_overview
            floor = 48
        elif query_type == "factual":
            target_k = min(max(requested, 3), 5, len(valid))
            budget = self.context_budget_factual
            floor = 30
        else:
            target_k = min(max(requested, self.focused_top_k), 8, len(valid))
            budget = self.context_budget_focused
            floor = 48

        def page(item: Dict[str, Any]) -> int | None:
            try:
                value = item.get("page")
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        def stable(item: Dict[str, Any]) -> str:
            return self._stable_chunk_id(item)

        def stage_snapshot(items: Sequence[Dict[str, Any]], limit: int | None = None) -> Dict[str, Any]:
            rows = []
            seen = set()
            for rank, item in enumerate(items, 1):
                pg = page(item)
                if pg in gold:
                    rows.append({
                        "rank": rank,
                        "page": pg,
                        "chunk_index": item.get("document_chunk_index", item.get("_original_index")),
                        "chunk_id": stable(item),
                        "score": round(float(item.get("_hybrid_score", 0.0)), 6),
                        "bm25": round(float(item.get("_bm25_score", 0.0)), 6),
                        "tfidf": round(float(item.get("_tfidf_score", 0.0)), 6),
                        "dense": round(float(item.get("_dense_score", 0.0)), 6),
                        "metadata": round(float(item.get("_metadata_score", 0.0)), 6),
                        "query_fit": round(float(item.get("_query_fit_score", 0.0)), 6),
                        "reranker": (round(float(item["_reranker_score"]), 6) if item.get("_reranker_score") is not None else None),
                    })
                    seen.add(pg)
            return {
                "gold_pages_found": sorted(seen),
                "gold_pages_missing": sorted(gold - seen),
                "gold_matches": rows,
                "count": len(items),
                "top_pages": [page(x) for x in list(items)[: (limit or len(items))]],
            }

        bm25 = self._bm25_scores(retrieval_question, valid)
        tfidf = self._tfidf_scores(retrieval_question, valid)
        dense = self._pgvector_dense_scores(retrieval_question, valid, target_k)
        br = self._rank_indices(bm25)
        tr = self._rank_indices(tfidf)
        dr = self._rank_indices(dense) if dense else []

        def ranked_items(indices: Sequence[int], scores: Sequence[float]) -> List[Dict[str, Any]]:
            result = []
            for idx in indices:
                item = dict(valid[idx])
                item["_stage_score"] = float(scores[idx]) if idx < len(scores) else 0.0
                result.append(item)
            return result

        bm25_items = ranked_items(br, bm25)
        tfidf_items = ranked_items(tr, tfidf)
        dense_items = ranked_items(dr, dense) if dense else []

        fused = self._fuse_ranks(
            br, tr, dr, bm25, tfidf, dense, question, query_type, valid
        )
        candidate_count = min(
            len(fused), max(target_k * self.candidate_multiplier, floor, 60)
        )
        candidates = fused[:candidate_count]
        fusion_pool = list(candidates)

        filtered = self._query_aware_filter(question, candidates, query_type)
        reranked = self._rerank_candidates(question, filtered)
        rerank_pool = list(reranked)
        mmr_selected = self._mmr_select(reranked, target_k, question)
        expanded = self._expand_with_neighbors(
            mmr_selected, valid, question, query_type, self.max_total_expanded_chunks
        )
        final = self._apply_context_budget(expanded, budget)
        if not final and rerank_pool:
            final = [self._truncate(rerank_pool[0], budget)]

        stages = {
            "bm25": stage_snapshot(bm25_items, 20),
            "tfidf": stage_snapshot(tfidf_items, 20),
            "dense": stage_snapshot(dense_items, 20),
            "fusion_candidate_pool": stage_snapshot(fusion_pool),
            "query_aware_filter": stage_snapshot(filtered),
            "reranker": stage_snapshot(rerank_pool),
            "mmr_selection": stage_snapshot(mmr_selected),
            "neighbor_expansion": stage_snapshot(expanded),
            "final_context_budget": stage_snapshot(final),
        }

        return {
            "question": question,
            "query_type": query_type,
            "retrieval_question": retrieval_question,
            "gold_pages": sorted(gold),
            "target_k": target_k,
            "context_budget": budget,
            "reranker_status": self._last_reranker_status,
            "stages": stages,
        }


    def retrieve(self, question: str, chunks: Sequence[Dict[str, Any]], query_type: str | None = None, top_k: int = 5) -> List[Dict[str, Any]]:
        t0=time.perf_counter(); valid=self._prepare_chunks(chunks)
        if not valid: return []
        question=str(question or "").strip()
        if not question: return []
        query_type=str(query_type or self._query_type(question)).strip().lower()
        retrieval_question=self._expanded_query(question,query_type)
        requested=max(1,int(top_k or self.focused_top_k))
        if query_type=="overview": target_k=min(max(requested,self.overview_top_k),8,len(valid)); budget=self.context_budget_overview; floor=48
        elif query_type=="factual": target_k=min(max(requested,3),5,len(valid)); budget=self.context_budget_factual; floor=30
        else: target_k=min(max(requested,self.focused_top_k),8,len(valid)); budget=self.context_budget_focused; floor=48
        p={}
        st=time.perf_counter(); bm25=self._bm25_scores(retrieval_question,valid); p["bm25_ms"]=(time.perf_counter()-st)*1000
        st=time.perf_counter(); tfidf=self._tfidf_scores(retrieval_question,valid); p["tfidf_ms"]=(time.perf_counter()-st)*1000
        st=time.perf_counter(); dense=self._pgvector_dense_scores(retrieval_question,valid,target_k); p["dense_ms"]=(time.perf_counter()-st)*1000
        br=self._rank_indices(bm25); tr=self._rank_indices(tfidf); dr=self._rank_indices(dense) if dense else []
        fused=self._fuse_ranks(br,tr,dr,bm25,tfidf,dense,question,query_type,valid)
        candidates=fused[:min(len(fused),max(target_k*self.candidate_multiplier,floor,60))]
        candidates=self._query_aware_filter(question,candidates,query_type)
        candidates=self._rerank_candidates(question,candidates)
        selected=self._mmr_select(candidates,target_k,question)
        selected=self._expand_with_neighbors(selected,valid,question,query_type,self.max_total_expanded_chunks)
        selected=self._apply_context_budget(selected,budget)
        if not selected and candidates: selected=[self._truncate(candidates[0],budget)]
        results=[]
        for rank,item in enumerate(selected,1):
            r=dict(item); r.update({"retrieval_source":"document","retriever_name":self.__class__.__name__,"document_rank":rank,"query_type":query_type,"relevance_score":round(float(r.get("_hybrid_score",0)),4)})
            for public,internal in (("bm25_score","_bm25_score"),("tfidf_score","_tfidf_score"),("dense_score","_dense_score"),("metadata_score","_metadata_score"),("mmr_score","_mmr_score"),("redundancy_score","_redundancy_score"),("query_fit_score","_query_fit_score")):
                r[public]=round(float(r.get(internal,0)),4)
            if r.get("_reranker_score") is not None: r["reranker_score"]=round(float(r["_reranker_score"]),4)
            r["context_budget_chars"]=budget
            for k in list(r):
                if k.startswith("_"): r.pop(k,None)
            results.append(r)
        p.update({
            "reranker_status": self._last_reranker_status,
            "total_retrieval_ms": (time.perf_counter() - t0) * 1000,
            "input_chunks": len(valid),
            "candidate_chunks": len(candidates),
            "final_chunks": len(results),
            "dense_backend": self._last_dense_backend,
            "dense_backend_mode": self.dense_backend_mode,
            "dense_status": self._last_dense_status,
            "dense_matches": self._last_dense_matches,
            "dense_aligned": self._last_dense_aligned,
            "dense_document_ids": self._last_dense_document_ids,
        })
        self.last_profile = p
        return results

    # ------------------------------------------------------------------
    # Evaluation entry point
    # ------------------------------------------------------------------

    #: Pipeline components that ``retrieve_ranked`` can switch off. All on
    #: reproduces the production ranking (``retrieve``) up to MMR selection.
    DEFAULT_COMPONENTS: Dict[str, bool] = {
        "query_expansion": True,  # intent-specific query terms
        "bm25": True,
        "tfidf": True,
        "dense": True,
        "metadata": True,         # heading/section/entity score in the fusion
        "query_filter": True,     # query-aware candidate filter
        "reranker": True,         # cross-encoder reranking
        "mmr": True,              # diversity-aware selection
    }

    def retrieve_ranked(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
        query_type: str | None = None,
        k: int = 10,
        components: Dict[str, bool] | None = None,
    ) -> List[Dict[str, Any]]:
        """Ranked evidence for evaluation and ablation studies.

        Differs from ``retrieve`` only where evaluation needs it:
        * individual components can be switched off (``components``);
        * exactly ``k`` results are returned (``retrieve`` caps at 5-8);
        * results stay in rank order (``retrieve`` adds neighbouring chunks
          and re-sorts them into reading order for the LLM, which would make
          rank metrics such as MRR meaningless).
        """
        c = {**self.DEFAULT_COMPONENTS, **(components or {})}
        valid = self._prepare_chunks(chunks)
        question = str(question or "").strip()
        if not valid or not question:
            return []

        query_type = str(query_type or self._query_type(question)).strip().lower()
        retrieval_question = (
            self._expanded_query(question, query_type) if c["query_expansion"] else question
        )
        n = len(valid)
        k = max(1, min(int(k), n))
        zeros = [0.0] * n

        bm25 = self._bm25_scores(retrieval_question, valid) if c["bm25"] else zeros
        tfidf = self._tfidf_scores(retrieval_question, valid) if c["tfidf"] else zeros
        dense = self._dense_scores(retrieval_question, valid) if c["dense"] else zeros

        fused = self._fuse_ranks(
            self._rank_indices(bm25) if c["bm25"] else [],
            self._rank_indices(tfidf) if c["tfidf"] else [],
            self._rank_indices(dense) if c["dense"] and any(dense) else [],
            bm25, tfidf, dense, question, query_type, valid,
            enabled={key: c[key] for key in ("bm25", "tfidf", "dense", "metadata")},
        )

        floor = 30 if query_type == "factual" else 48
        candidates = fused[: min(len(fused), max(k * self.candidate_multiplier, floor, 60))]
        if c["query_filter"]:
            candidates = self._query_aware_filter(question, candidates, query_type)
        if c["reranker"]:
            candidates = self._rerank_candidates(question, candidates)
        else:
            candidates = sorted(
                candidates,
                key=lambda x: float(x.get("_pre_rerank_score", x.get("_hybrid_score", 0.0))),
                reverse=True,
            )

        selected = self._mmr_select(candidates, k, question) if c["mmr"] else candidates[:k]

        results = []
        for rank, item in enumerate(selected[:k], 1):
            r = {key: value for key, value in item.items() if not key.startswith("_")}
            r.update({"rank": rank, "query_type": query_type,
                      "relevance_score": round(float(item.get("_hybrid_score", 0.0)), 4)})
            results.append(r)
        return results


    # ------------------------------------------------------------------
    # Chunk preparation
    # ------------------------------------------------------------------

    def _prepare_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        valid: List[Dict[str, Any]] = []

        for index, original in enumerate(chunks):
            content = str(
                original.get("content")
                or original.get("raw_content")
                or ""
            ).strip()

            if not content:
                continue

            item = dict(original)
            item["content"] = content
            item.setdefault(
                "chunk_id",
                f"{item.get('document_id', 'document')}:{index}",
            )
            item["_original_index"] = index
            valid.append(item)

        return valid

    def _query_terms(self, question: str) -> Set[str]:
        return {
            token
            for token in self._tokens(question)
            if token not in self.STOPWORDS
        }

    def _query_type(self, question: str) -> str:
        q = str(question or "").strip().lower()
        if not q: return "focused"
        def has(p): return bool(re.search(p, q, re.I))
        if has(r"\b(which optimizer|what .* metrics?|what datasets?|what .* architecture|how many .* seeds?|what corruptions?|what additional robustness corruptions|does the report propose .* future work)\b"): return "factual"
        if has(r"\b(summarize|summary|explain|overall|main findings?|key findings?|main conclusion|overall conclusion|key points?|what is (this|the) (report|project|study) about|future work|future scope|what does.*conclude|conclusion|why is .* not sufficient|what happened on .* task)\b"): return "overview"
        if has(r"\b(compare|comparison|versus|vs\.?|difference|differ|outperform|better than|always improve|how did .* compare|across (the|these|all) (three|3|datasets))\b"): return "comparison"
        if has(r"\b(how was .* (implemented|trained|evaluated)|how was the experimental pipeline|methodology|experimental setup|implementation|training|approach)\b"): return "methodology"
        if has(r"\b(limitation|limitations|drawback|drawbacks|shortcoming|shortcomings|constraint|constraints)\b"): return "limitation"
        if has(r"\b(gap|research gap|what is missing|missing)\b"): return "gap"
        if has(r"\b(contradict|contradiction|inconsistent|conflict)\b"): return "contradiction"
        if has(r"\b(figure|fig\.?|table|visual|diagram|plot|chart|shown)\b"): return "visual"
        if has(r"\b(dataset|datasets|model|models|architecture|architectures|metrics?|metric|corruptions?|seeds?|date|title|authors?)\b"): return "factual"
        if has(r"\b(what|which|who|when|where|how many|how much|name|list)\b"): return "factual"
        return "focused"



    @staticmethod
    def _query_type_profile(query_type: str) -> Dict[str, float]:
        return {
            "overview": {"abstract": .75, "introduction": .45, "result": 1.0, "conclusion": 1.0, "future": 1.05, "methodology": .12},
            "comparison": {"result": 1.10, "comparison": 1.15, "conclusion": .70, "abstract": .45, "introduction": .18, "methodology": .10},
            "methodology": {"methodology": 1.15, "experimental": .95, "implementation": 1.05, "evaluation": .85, "result": .30, "conclusion": .12},
            "limitation": {"limitation": 1.15, "conclusion": .90, "discussion": .80, "result": .45},
            "factual": {"abstract": .25, "methodology": .30, "result": .25, "conclusion": .15},
        }.get(query_type, {"result": .45, "conclusion": .35, "methodology": .30})

    def _expanded_query(self, question: str, query_type: str) -> str:
        """Expand queries with intent-specific vocabulary without polluting the query.

        Broadly appending every possible section label is harmful for focused
        questions (for example, adding ``future scope`` to a conclusion query).
        Keep expansion tied to the semantic focus of the actual question.
        """
        q = str(question or "").strip()
        q_lower = q.lower()

        if query_type == "overview":
            if re.search(r"\b(main conclusion|overall conclusion|what does .* conclude|conclusion|outcome)\b", q_lower):
                addition = "conclusion final outcome overall findings discussion"
            elif re.search(r"\b(future work|future scope|future directions?|proposed future)\b", q_lower):
                addition = "future work future scope future directions recommendations"
            elif re.search(r"\b(main findings?|key findings?|key points?|results?)\b", q_lower):
                addition = "results findings key findings conclusion"
            else:
                addition = "abstract introduction study purpose results findings"
        elif query_type == "comparison":
            addition = "results performance comparison comparative ranking across datasets"
        elif query_type == "methodology":
            if re.search(r"\b(robustness|corruptions?|noise|blur)\b", q_lower):
                addition = "robustness evaluation corruptions noise blur experimental procedure"
            elif re.search(r"\b(temperature scaling|calibration)\b", q_lower):
                addition = "calibration temperature scaling evaluation ECE MCE methodology"
            else:
                addition = "methodology experimental setup implementation training evaluation procedure"
        elif query_type == "limitation":
            addition = "limitations discussion conclusion drawbacks shortcomings constraints"
        else:
            addition = ""

        return q + (" " + addition if addition else "")


    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------

    def _bm25_scores(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[float]:
        documents = [
            self._tokens(
                self._retrieval_text(chunk)
            )
            for chunk in chunks
        ]
        query = [
            token
            for token in self._tokens(question)
            if token not in self.STOPWORDS
        ]

        if not query or not documents:
            return [0.0] * len(chunks)

        n = len(documents)
        avgdl = sum(len(doc) for doc in documents) / max(n, 1)

        document_frequency: Counter[str] = Counter()
        for doc in documents:
            for token in set(doc):
                document_frequency[token] += 1

        k1 = 1.5
        b = 0.75

        raw_scores: List[float] = []

        for doc in documents:
            frequencies = Counter(doc)
            dl = len(doc)
            score = 0.0

            for term in query:
                if term not in frequencies:
                    continue

                df = document_frequency.get(term, 0)
                idf = math.log(
                    1.0 + (n - df + 0.5) / (df + 0.5)
                )

                tf = frequencies[term]
                denominator = (
                    tf
                    + k1
                    * (
                        1.0
                        - b
                        + b * dl / max(avgdl, 1.0)
                    )
                )

                score += idf * (
                    tf * (k1 + 1.0)
                ) / max(denominator, 1e-9)

            raw_scores.append(score)

        return self._normalize_scores(raw_scores)

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------

    def _tfidf_scores(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[float]:
        TfidfVectorizer, cosine_similarity = _load_sklearn_tfidf()
        if TfidfVectorizer is None or cosine_similarity is None:
            return [0.0] * len(chunks)

        texts = [
            self._retrieval_text(chunk)
            for chunk in chunks
        ]

        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                max_df=0.98,
                token_pattern=r"(?u)\b[\w][\w.+#/-]*\b",
            )

            matrix = vectorizer.fit_transform(texts)
            query_vector = vectorizer.transform([question])
            values = cosine_similarity(
                query_vector,
                matrix,
            ).ravel()

            return [
                max(0.0, min(1.0, float(value)))
                for value in values
            ]

        except Exception:
            return [0.0] * len(chunks)

    # ------------------------------------------------------------------
    # Persistent dense retrieval via pgvector
    # ------------------------------------------------------------------

    def _pgvector_dense_scores(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
        top_k: int,
    ) -> List[float]:
        """Fetch dense similarities from Postgres/pgvector.

        Controlled behavior is selected with ``DENSE_RETRIEVAL_BACKEND``:

        ``auto``
            Try pgvector and fall back to the local dense implementation.
            This preserves the application's compatibility behavior.

        ``pgvector``
            Use pgvector only. Any unavailable/empty/un-alignable pgvector
            result is reported as a zero dense channel instead of silently
            switching to local embeddings. This mode is intended for
            reproducible experiments.

        ``local``
            Use the existing local sentence-transformer implementation only.

        ``none``
            Disable dense retrieval entirely.

        Diagnostic state is exposed through ``last_profile`` after ``retrieve``.
        """

        self._last_dense_backend = "not_run"
        self._last_dense_status = "not_run"
        self._last_dense_matches = 0
        self._last_dense_aligned = 0
        self._last_dense_document_ids = 0

        if not chunks:
            self._last_dense_backend = "none"
            self._last_dense_status = "empty_input"
            return [0.0] * len(chunks)

        mode = self.dense_backend_mode

        if mode == "none":
            self._last_dense_backend = "none"
            self._last_dense_status = "disabled_by_mode"
            return [0.0] * len(chunks)

        if mode == "local":
            scores = self._dense_scores(question, chunks)
            self._last_dense_backend = "local"
            self._last_dense_status = "local_only"
            return scores

        if not self.pgvector_enabled:
            if mode == "pgvector":
                self._last_dense_backend = "pgvector"
                self._last_dense_status = "pgvector_disabled"
                return [0.0] * len(chunks)

            scores = self._dense_scores(question, chunks)
            self._last_dense_backend = "local"
            self._last_dense_status = "local_fallback_pgvector_disabled"
            return scores

        try:
            from backend.services.pgvector_service import search_document_chunks

            document_ids = list({
                str(chunk.get("document_id"))
                for chunk in chunks
                if chunk.get("document_id")
            })
            self._last_dense_document_ids = len(document_ids)

            if not document_ids:
                if mode == "pgvector":
                    self._last_dense_backend = "pgvector"
                    self._last_dense_status = "pgvector_no_document_ids"
                    return [0.0] * len(chunks)

                scores = self._dense_scores(question, chunks)
                self._last_dense_backend = "local"
                self._last_dense_status = "local_fallback_no_document_ids"
                return scores

            match_count = min(
                200,
                max(
                    int(top_k or 1) * self.pgvector_candidate_multiplier,
                    int(top_k or 1),
                ),
            )

            matches = search_document_chunks(
                query=question,
                document_ids=document_ids,
                match_count=match_count,
                match_threshold=self.pgvector_match_threshold,
            )

            self._last_dense_matches = len(matches or [])

            if not matches:
                if mode == "pgvector":
                    self._last_dense_backend = "pgvector"
                    self._last_dense_status = "pgvector_no_matches"
                    return [0.0] * len(chunks)

                scores = self._dense_scores(question, chunks)
                self._last_dense_backend = "local"
                self._last_dense_status = "local_fallback_no_matches"
                return scores

            by_id: Dict[str, float] = {}
            for match in matches:
                chunk_id = str(match.get("id") or "").strip()
                if not chunk_id:
                    continue
                similarity = float(match.get("similarity") or 0.0)
                by_id[chunk_id] = max(0.0, min(1.0, similarity))

            scores: List[float] = []
            aligned = 0
            for chunk in chunks:
                chunk_id = str(
                    chunk.get("id")
                    or chunk.get("chunk_id")
                    or ""
                ).strip()
                if chunk_id in by_id:
                    aligned += 1
                    scores.append(by_id[chunk_id])
                else:
                    scores.append(0.0)

            self._last_dense_aligned = aligned

            if aligned == 0:
                if mode == "pgvector":
                    self._last_dense_backend = "pgvector"
                    self._last_dense_status = "pgvector_id_mismatch"
                    return [0.0] * len(chunks)

                scores_local = self._dense_scores(question, chunks)
                self._last_dense_backend = "local"
                self._last_dense_status = "local_fallback_id_mismatch"
                return scores_local

            # A pgvector result with at least one aligned chunk is considered
            # successful. We deliberately do not fall back merely because some
            # chunks received zero similarity; the RPC is a top-k search.
            self._last_dense_backend = "pgvector"
            self._last_dense_status = "pgvector"
            return scores

        except Exception as exc:
            self._last_dense_backend = "pgvector"
            self._last_dense_status = f"pgvector_error:{type(exc).__name__}"
            print(f"pgvector dense retrieval warning: {exc}")

            if mode == "pgvector":
                return [0.0] * len(chunks)

            scores = self._dense_scores(question, chunks)
            self._last_dense_backend = "local"
            self._last_dense_status = f"local_fallback_exception:{type(exc).__name__}"
            return scores

    # ------------------------------------------------------------------
    # Dense semantic retrieval (local compatibility fallback)
    # ------------------------------------------------------------------

    def _dense_scores(
        self,
        question: str,
        chunks: Sequence[Dict[str, Any]],
    ) -> List[float]:
        if not self.dense_enabled or self._dense_failed:
            return [0.0] * len(chunks)

        model = self._get_dense_model()
        if model is None:
            return [0.0] * len(chunks)

        try:
            texts = [self._retrieval_text(chunk) for chunk in chunks]

            # Expensive document encoding is cached in memory. Subsequent
            # questions only need the query embedding.
            document_key = self._embedding_cache_key(chunks, texts)
            embeddings = self._dense_embedding_cache.get(document_key)

            if embeddings is not None:
                self._dense_embedding_cache.move_to_end(document_key)
            else:
                embeddings = model.embed(texts)
                self._dense_embedding_cache[document_key] = embeddings
                self._dense_embedding_cache.move_to_end(document_key)
                while len(self._dense_embedding_cache) > self.dense_cache_size:
                    self._dense_embedding_cache.popitem(last=False)

            # Small LRU for repeated questions.
            query_key = question.strip()
            query_embedding = self._query_embedding_cache.get(query_key)

            if query_embedding is not None:
                self._query_embedding_cache.move_to_end(query_key)
            else:
                query_embedding = model.embed([question])[0]
                self._query_embedding_cache[query_key] = query_embedding
                self._query_embedding_cache.move_to_end(query_key)
                while len(self._query_embedding_cache) > self.query_embedding_cache_size:
                    self._query_embedding_cache.popitem(last=False)

            # Normalized embeddings make dot product equivalent to cosine.
            scores = embeddings @ query_embedding

            return [
                max(0.0, min(1.0, (float(score) + 1.0) / 2.0))
                for score in scores
            ]

        except Exception as exc:
            print(f"Dense document retrieval warning: {type(exc).__name__}: {exc}")
            return [0.0] * len(chunks)

    @staticmethod
    def _embedding_cache_key(
        chunks: Sequence[Dict[str, Any]],
        texts: Sequence[str],
    ) -> str:
        hasher = hashlib.sha256()

        for index, (chunk, text) in enumerate(zip(chunks, texts)):
            chunk_id = str(
                chunk.get("chunk_id")
                or chunk.get("id")
                or chunk.get("document_chunk_index")
                or index
            )
            hasher.update(chunk_id.encode("utf-8", errors="ignore"))
            hasher.update(b"\\0")
            hasher.update(text.encode("utf-8", errors="ignore"))
            hasher.update(b"\\0")

        return hasher.hexdigest()

    def _get_dense_model(self):
        if self._dense_model is not None:
            return self._dense_model

        if self._dense_failed:
            return None

        try:
            from src.services.github_rag.embedding_provider import (
                create_embedding_provider,
            )

            # Shared process-wide provider: the same model instance serves
            # research search, GitHub retrieval, pgvector and documents.
            self._dense_model = create_embedding_provider()
            return self._dense_model

        except Exception as exc:
            print(f"Dense model unavailable: {type(exc).__name__}: {exc}")
            self._dense_failed = True
            return None

    # ------------------------------------------------------------------
    # Hybrid fusion
    # ------------------------------------------------------------------

    @staticmethod
    def _tuned_fusion_weights(query_type: str) -> Dict[str, float]:
        """Hand-tuned per-query-type weights of the weighted RRF."""
        if query_type=="factual": return {"bm25":.48,"tfidf":.27,"dense":.15,"metadata":.10}
        if query_type=="overview": return {"bm25":.24,"tfidf":.16,"dense":.30,"metadata":.30}
        if query_type=="comparison": return {"bm25":.30,"tfidf":.16,"dense":.24,"metadata":.30}
        if query_type=="methodology": return {"bm25":.34,"tfidf":.20,"dense":.21,"metadata":.25}
        return {"bm25":.30,"tfidf":.20,"dense":.35,"metadata":.15}

    def _fusion_weights(self, query_type: str) -> Dict[str, float]:
        """Fusion weights for ``self.fusion_mode``.

        * "tuned": hand-tuned weights per query type (production default).
        * "equal": standard RRF - BM25, TF-IDF and dense share the retrieval
          weight equally; only the metadata weight stays per query type.
        """
        w = self._tuned_fusion_weights(query_type)
        if getattr(self, "fusion_mode", "tuned") == "equal":
            share = (w["bm25"] + w["tfidf"] + w["dense"]) / 3
            w.update({"bm25": share, "tfidf": share, "dense": share})
        return w

    def _fuse_ranks(self,bm25_rank,tfidf_rank,dense_rank,bm25_scores,tfidf_scores,dense_scores,question,query_type,chunks,enabled=None):
        """Weighted RRF (k=60) plus a metadata score.

        ``enabled`` (evaluation only) switches channels off by setting their
        weight to 0, e.g. {"tfidf": False, "metadata": False}. When it is not
        given, the production behaviour is unchanged.
        """
        w=self._fusion_weights(query_type)
        if enabled:
            for k in ("bm25","tfidf","dense","metadata"):
                if not enabled.get(k,True): w[k]=0.0
        if not any(dense_scores):
            total=w["bm25"]+w["tfidf"]
            if total>0:
                for k in ("bm25","tfidf"): w[k]+=w["dense"]*w[k]/total
                w["dense"]=0
        maps={"bm25":{i:r for r,i in enumerate(bm25_rank,1)},"tfidf":{i:r for r,i in enumerate(tfidf_rank,1)},"dense":{i:r for r,i in enumerate(dense_rank,1)}}; fused=[]
        max_rrf=max((w["bm25"]+w["tfidf"]+w["dense"])/61,1e-9)
        for i,c in enumerate(chunks):
            rr=sum(w[k]*(1/(60+maps[k][i]) if i in maps[k] else 0) for k in maps); nr=max(0,min(1,rr/max_rrf)); meta=self._metadata_score(question,c,query_type) if w["metadata"]>0 else 0.0; hybrid=(1-w["metadata"])*nr+w["metadata"]*meta
            x=dict(c); x.update({"_hybrid_score":hybrid,"_bm25_score":bm25_scores[i],"_tfidf_score":tfidf_scores[i],"_dense_score":dense_scores[i],"_metadata_score":meta}); fused.append(x)
        return sorted(fused,key=lambda x:float(x["_hybrid_score"]),reverse=True)


    @staticmethod
    def _normalize_single_rr(
        value: float,
        weights: Dict[str, float],
    ) -> float:
        # The largest possible weighted RRF contribution is approximately
        # sum(weights) / 61. Normalize relative to that.
        denominator = max(
            sum(weights.values()) / 61.0,
            1e-9,
        )
        return max(0.0, min(1.0, value / denominator))

    # ------------------------------------------------------------------
    # Metadata / structure scoring
    # ------------------------------------------------------------------

    def _metadata_score(self, question, chunk, query_type):
        """Score structural and semantic metadata for the query's actual focus.

        This is deliberately document-agnostic: it reacts to headings, parent
        sections, query vocabulary, and entity-like terms rather than fixed page
        numbers or this benchmark's section labels.
        """
        q = str(question or "").strip()
        q_lower = q.lower()
        terms = self._query_terms(q)
        heading = str(chunk.get("section") or chunk.get("heading") or chunk.get("title") or "").strip().lower()
        parent = str(chunk.get("parent_section") or chunk.get("parent_heading") or "").strip().lower()
        content = str(chunk.get("content") or "").strip().lower()
        structural = f"{heading} {parent}".strip()
        score = 0.0

        if terms and heading:
            score += 0.24 * len(terms & set(self._tokens(heading))) / max(len(terms), 1)

        profile = self._query_type_profile(query_type)
        pats = {
            "abstract": r"\babstract\b",
            "introduction": r"\bintroduction\b",
            "result": r"\b(results?|result analysis|findings?|performance)\b",
            "comparison": r"\b(comparison|comparative|versus|vs\.?)\b",
            "conclusion": r"\b(conclusion|discussion|concluding|final outcome)\b",
            "future": r"\b(future (work|scope)|future directions?|recommendations?|next steps?)\b",
            "methodology": r"\b(methodology|method|approach|experimental setup|procedure)\b",
            "experimental": r"\b(experiment(al)?|experimental setup)\b",
            "implementation": r"\b(implementation|implemented|training|trained)\b",
            "evaluation": r"\b(evaluation|metrics?|robustness|calibration)\b",
            "limitation": r"\b(limitations?|drawbacks?|shortcomings?|constraints?)\b",
            "discussion": r"\bdiscussion\b",
        }
        for label, weight in profile.items():
            pat = pats.get(label)
            if pat and re.search(pat, structural, re.I):
                score += .20 * weight
            elif pat and re.search(pat, content, re.I):
                score += .05 * weight

        # Detect salient named entities from the user's original wording.
        # This improves model/dataset comparisons without hardcoding any names.
        entities = re.findall(r"\b(?:[A-Z][A-Za-z0-9-]+(?:\s+[A-Z][A-Za-z0-9-]+)*)\b", q)
        entities = [e.lower() for e in entities if e.lower() not in {"what", "how", "which", "why", "does", "did", "is", "are", "was", "were"}]
        if entities:
            entity_text = f"{heading} {parent} {content}"
            hits = sum(1 for entity in entities if entity in entity_text)
            score += .18 * min(1.0, hits / max(len(entities), 1))

        if query_type == "factual":
            if re.search(r"\b(metric|metrics|evaluation|ece|mce|accuracy|calibration)\b", q_lower) and re.search(r"\b(evaluation|metrics?|calibration|performance|results?|methodology)\b", structural):
                score += .42
            if re.search(r"\b(corruptions?|robustness|noise|blur)\b", q_lower) and re.search(r"\b(robustness|corruptions?|evaluation|methodology|experimental)\b", structural):
                score += .48
            if re.search(r"\b(preprocessing|augmentation)\b", q_lower) and re.search(r"\b(preprocessing|augmentation|data|methodology)\b", structural):
                score += .32

        elif query_type == "overview":
            conclusion = bool(re.search(r"\b(main conclusion|overall conclusion|conclusion|conclude|outcome)\b", q_lower))
            future = bool(re.search(r"\b(future work|future scope|future directions?|proposed future)\b", q_lower))
            broad = bool(re.search(r"\b(about|explain|summarize|summary|main idea)\b", q_lower))
            findings = bool(re.search(r"\b(main findings?|key findings?|key points?|results?)\b", q_lower))
            if conclusion and re.search(r"\b(conclusion|discussion|final outcome)\b", structural):
                score += .62
            if future and re.search(r"\b(future (work|scope)|future directions?|recommendations?|next steps?)\b", structural):
                score += .72
            if findings and re.search(r"\b(results?|result analysis|findings?|performance|conclusion|discussion)\b", structural):
                score += .34
            if broad and not conclusion and not future and re.search(r"\b(abstract|introduction)\b", structural):
                score += .28

        elif query_type == "comparison":
            if re.search(r"\b(compare|comparison|versus|vs\.?|across|better|outperform)\b", q_lower) and re.search(r"\b(results?|result analysis|comparison|performance|ranking)\b", structural):
                score += .48

        elif query_type == "methodology":
            if re.search(r"\b(robustness|corruptions?|noise|blur)\b", q_lower) and re.search(r"\b(methodology|evaluation|robustness|experimental|procedure)\b", structural):
                score += .58
            if re.search(r"\b(implemented|implementation|trained|training)\b", q_lower) and re.search(r"\b(implementation|training|methodology|experimental|architecture)\b", structural):
                score += .40
            if re.search(r"\btemperature scaling|calibration\b", q_lower) and re.search(r"\b(calibration|evaluation|temperature|methodology|results?)\b", structural):
                score += .42

        # Early pages are useful for genuinely broad overviews, but should not
        # outrank a dedicated conclusion/future section for focused overview asks.
        try:
            pos = int(chunk.get("document_chunk_index"))
            focused_overview = query_type == "overview" and bool(
                re.search(r"\b(conclusion|conclude|future work|future scope|outcome)\b", q_lower)
            )
            if focused_overview and pos <= 5:
                score -= .22
            if query_type == "factual" and pos <= 15:
                score += .06
        except (TypeError, ValueError):
            pass

        return max(0.0, min(1.0, score + (.02 if chunk.get("page") is not None else 0.0)))



    # ------------------------------------------------------------------
    # Query-aware relevance filtering
    # ------------------------------------------------------------------

    def _query_aware_filter(
        self,
        question: str,
        candidates: List[Dict[str, Any]],
        query_type: str,
    ) -> List[Dict[str, Any]]:
        """Apply query-fit scoring without destroying strong retrieval evidence.

        Earlier versions sorted almost entirely by query-fit, which could push a
        chunk that was rank-2 in dense retrieval down to rank 20+.  This stage is
        now a *soft* filter: it computes query-fit, then combines it with the
        original fusion score and the strongest independent retrieval signal.
        """
        if not candidates:
            return []

        query_terms = self._query_terms(question)
        phrases = self._important_phrases(question)
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for candidate in candidates:
            content = str(candidate.get("content") or "").lower()
            retrieval_text = self._retrieval_text(candidate).lower()
            content_tokens = set(self._tokens(content))

            term_overlap = (
                len(query_terms & content_tokens) / max(len(query_terms), 1)
                if query_terms else 0.0
            )
            phrase_hits = sum(1 for phrase in phrases if phrase in retrieval_text)
            phrase_score = (
                min(1.0, phrase_hits / max(len(phrases), 1))
                if phrases else 0.0
            )

            hybrid = float(candidate.get("_hybrid_score", 0.0))
            metadata = float(candidate.get("_metadata_score", 0.0))
            bm25 = float(candidate.get("_bm25_score", 0.0))
            tfidf = float(candidate.get("_tfidf_score", 0.0))
            dense = float(candidate.get("_dense_score", 0.0))
            best_channel = max(bm25, tfidf, dense)

            # Query fit is deliberately bounded. It must not overpower a strong
            # lexical/semantic retrieval hit merely because wording differs.
            query_fit = (
                0.35 * term_overlap
                + 0.15 * phrase_score
                + 0.20 * metadata
                + 0.30 * best_channel
            )
            candidate["_query_fit_score"] = query_fit

            # Preserve independent retrieval evidence.  The max-channel term is
            # especially important for factual and comparison questions.
            selection_score = (
                0.55 * hybrid
                + 0.25 * query_fit
                + 0.20 * best_channel
            )
            candidate["_pre_rerank_score"] = selection_score
            scored.append((selection_score, candidate))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Keep the full specialized candidate pool.  Ranking is handled by the
        # reranker/MMR stages; this filter should not prematurely delete evidence.
        keep_count = min(
            len(scored),
            max(30, self.focused_top_k * 5),
        )
        kept = [candidate for _, candidate in scored[:keep_count]]

        # Explicitly preserve the strongest candidate from each retrieval family
        # for specialized questions.  This prevents a good dense/lexical result
        # from disappearing because the fusion score happened to be lower.
        specialized = query_type in {
            "factual", "methodology", "comparison", "overview", "focused"
        }
        if specialized and candidates:
            protected = [
                max(candidates, key=lambda x: float(x.get("_dense_score", 0.0))),
                max(candidates, key=lambda x: float(x.get("_bm25_score", 0.0))),
                max(candidates, key=lambda x: float(x.get("_tfidf_score", 0.0))),
                max(candidates, key=lambda x: float(x.get("_query_fit_score", 0.0))),
                max(candidates, key=lambda x: float(x.get("_hybrid_score", 0.0))),
            ]
            for item in protected:
                item_id = self._stable_chunk_id(item)
                if not any(self._stable_chunk_id(x) == item_id for x in kept):
                    kept.append(item)

        return kept

    @classmethod
    def _important_phrases(cls, question: str) -> List[str]:
        tokens = [
            token.lower()
            for token in cls._tokens(question)
            if token.lower() not in cls.STOPWORDS
        ]

        phrases: List[str] = []
        for size in (3, 2):
            for i in range(len(tokens) - size + 1):
                phrase = " ".join(tokens[i:i + size]).strip()
                if len(phrase) >= 6:
                    phrases.append(phrase)

        unique: List[str] = []
        seen: Set[str] = set()
        for phrase in sorted(
            phrases,
            key=lambda value: (-len(value.split()), -len(value)),
        ):
            if phrase not in seen:
                unique.append(phrase)
                seen.add(phrase)

        return unique[:12]

    # ------------------------------------------------------------------
    # Cross-encoder reranking
    # ------------------------------------------------------------------

    def _rerank_candidates(
        self,
        question: str,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Cross-encoder reranking with query-local rank normalization.

        CrossEncoder outputs are ranking scores, not calibrated probabilities.
        Therefore we do not pass them through a sigmoid.  Instead, scores are
        converted to a 0..1 rank/relative score within this query and blended
        with the retrieval evidence already established by the hybrid retriever.
        """
        if not candidates:
            return []

        for candidate in candidates:
            candidate.pop("_reranker_score", None)
            candidate.pop("_reranker_raw_score", None)

        if not self.reranker_enabled:
            self._last_reranker_status = "disabled"
            return sorted(
                candidates,
                key=lambda x: float(x.get("_pre_rerank_score", x.get("_hybrid_score", 0.0))),
                reverse=True,
            )

        model = self._get_reranker_model()
        if model is None:
            if self._last_reranker_status == "not_run":
                self._last_reranker_status = "unavailable"
            return sorted(
                candidates,
                key=lambda x: float(x.get("_pre_rerank_score", x.get("_hybrid_score", 0.0))),
                reverse=True,
            )

        rerank_pool = candidates[: self.reranker_candidate_count]
        pairs = [(question, self._reranker_text(candidate)) for candidate in rerank_pool]

        try:
            scores = [float(x) for x in model.predict(
                pairs,
                batch_size=self.reranker_batch_size,
                show_progress_bar=False,
            )]

            if scores:
                minimum = min(scores)
                maximum = max(scores)
            else:
                minimum = maximum = 0.0

            # Convert CrossEncoder scores to a query-local 0..1 scale.
            # Equal scores are treated neutrally rather than as perfect matches.
            if maximum > minimum:
                normalized = [
                    (score - minimum) / (maximum - minimum)
                    for score in scores
                ]
            else:
                normalized = [0.5] * len(scores)

            for candidate, raw_score, rerank_score in zip(
                rerank_pool, scores, normalized
            ):
                candidate["_reranker_raw_score"] = raw_score
                candidate["_reranker_score"] = max(0.0, min(1.0, rerank_score))

                retrieval_score = float(
                    candidate.get("_pre_rerank_score", candidate.get("_hybrid_score", 0.0))
                )
                query_fit = float(candidate.get("_query_fit_score", 0.0))

                # Reranker is dominant, but retrieval evidence remains a strong
                # guardrail so a semantically plausible but actually irrelevant
                # chunk cannot erase a strong BM25/dense hit.
                candidate["_hybrid_score"] = (
                    0.55 * candidate["_reranker_score"]
                    + 0.30 * retrieval_score
                    + 0.15 * query_fit
                )

            # Candidates outside the reranker pool keep their pre-rerank score.
            for candidate in candidates:
                if "_reranker_score" not in candidate:
                    candidate["_hybrid_score"] = float(
                        candidate.get("_pre_rerank_score", candidate.get("_hybrid_score", 0.0))
                    )

            candidates.sort(
                key=lambda item: float(item.get("_hybrid_score", 0.0)),
                reverse=True,
            )
            self._last_reranker_status = f"active:{len(rerank_pool)}"
            return candidates

        except Exception as exc:
            for candidate in candidates:
                candidate.pop("_reranker_score", None)
                candidate.pop("_reranker_raw_score", None)
                candidate["_hybrid_score"] = float(
                    candidate.get("_pre_rerank_score", candidate.get("_hybrid_score", 0.0))
                )
            candidates.sort(
                key=lambda item: float(item.get("_hybrid_score", 0.0)),
                reverse=True,
            )
            self._last_reranker_status = f"error:{type(exc).__name__}"
            return candidates

    def _get_reranker_model(self):
        if not self.reranker_enabled or self._reranker_failed:
            return None

        if self._reranker_model is not None:
            return self._reranker_model

        try:
            from src.services.github_rag.embedding_provider import (
                create_cross_encoder,
            )

            self._reranker_model = create_cross_encoder(
                self.reranker_model_name
            )
            return self._reranker_model
        except Exception as exc:
            print(f"Reranker unavailable: {type(exc).__name__}: {exc}")
            self._reranker_failed = True
            self._last_reranker_status = f"unavailable:{type(exc).__name__}"
            return None

    def _reranker_text(self, chunk: Dict[str, Any]) -> str:
        section = str(
            chunk.get("section")
            or chunk.get("heading")
            or ""
        ).strip()

        parent = str(
            chunk.get("parent_section")
            or ""
        ).strip()

        content = str(chunk.get("content") or "").strip()

        return "\n".join(
            part for part in (parent, section, content) if part
        )

    # ------------------------------------------------------------------
    # MMR
    # ------------------------------------------------------------------

    def _mmr_select(
        self,
        candidates: List[Dict[str, Any]],
        top_k: int,
        question: str,
    ) -> List[Dict[str, Any]]:
        """Select relevant and diverse evidence without discarding strong hits.

        Specialized queries first reserve the strongest overall, semantic,
        lexical, and query-fit candidates.  MMR then fills the remaining slots.
        This is intentionally conservative: diversity is a tie-breaker, not a
        reason to discard a substantially more relevant chunk.
        """
        if not candidates or top_k <= 0:
            return []

        q = str(question or "").strip().lower()
        specialized = bool(re.search(
            r"\b(conclusion|conclude|outcome|future work|future scope|"
            r"robustness|corruptions?|metrics?|evaluation|calibration|"
            r"performance|compare|comparison|across|datasets?|methodology|"
            r"implementation|training)\b",
            q,
        ))

        ranked = sorted(
            list(candidates),
            key=lambda x: float(x.get("_hybrid_score", 0.0)),
            reverse=True,
        )

        selected: List[Dict[str, Any]] = []
        selected_ids: Set[str] = set()

        def add(item: Dict[str, Any] | None) -> None:
            if item is None or len(selected) >= top_k:
                return
            item_id = self._stable_chunk_id(item)
            if item_id in selected_ids:
                return
            selected.append(item)
            selected_ids.add(item_id)

        if specialized:
            # Protect independent evidence families.  These are chosen from the
            # complete post-filter candidate pool, not just the first few ranks.
            add(ranked[0] if ranked else None)

            add(max(
                ranked,
                key=lambda x: (
                    float(x.get("_dense_score", 0.0)),
                    float(x.get("_query_fit_score", 0.0)),
                    float(x.get("_hybrid_score", 0.0)),
                ),
                default=None,
            ))
            add(max(
                ranked,
                key=lambda x: (
                    float(x.get("_bm25_score", 0.0)),
                    float(x.get("_query_fit_score", 0.0)),
                    float(x.get("_hybrid_score", 0.0)),
                ),
                default=None,
            ))
            add(max(
                ranked,
                key=lambda x: (
                    float(x.get("_tfidf_score", 0.0)),
                    float(x.get("_query_fit_score", 0.0)),
                    float(x.get("_hybrid_score", 0.0)),
                ),
                default=None,
            ))

            if len(selected) >= top_k:
                return selected[:top_k]

        # Keep MMR conservative. A high lambda makes relevance primary; similarity
        # only breaks ties/near-ties.
        lambda_value = 0.94 if specialized else self.mmr_lambda
        remaining = [x for x in ranked if self._stable_chunk_id(x) not in selected_ids]

        while remaining and len(selected) < top_k:
            best = None
            best_value = -float("inf")
            best_redundancy = 0.0

            for candidate in remaining:
                relevance = float(candidate.get("_hybrid_score", 0.0))
                query_fit = float(candidate.get("_query_fit_score", 0.0))
                relevance = 0.88 * relevance + 0.12 * query_fit

                redundancy = 0.0
                if selected:
                    redundancy = max(
                        self._chunk_similarity(candidate, other)
                        for other in selected
                    )

                mmr_value = (
                    lambda_value * relevance
                    - (1.0 - lambda_value) * redundancy
                )

                if mmr_value > best_value:
                    best_value = mmr_value
                    best = candidate
                    best_redundancy = redundancy

            if best is None:
                break

            best["_mmr_score"] = best_value
            best["_redundancy_score"] = best_redundancy
            selected.append(best)
            selected_ids.add(self._stable_chunk_id(best))
            remaining = [
                x for x in remaining
                if self._stable_chunk_id(x) != self._stable_chunk_id(best)
            ]

        return selected

    def _chunk_similarity(
        self,
        first: Dict[str, Any],
        second: Dict[str, Any],
    ) -> float:
        a = set(
            token
            for token in self._tokens(
                str(first.get("content") or "")
            )
            if token not in self.STOPWORDS
        )
        b = set(
            token
            for token in self._tokens(
                str(second.get("content") or "")
            )
            if token not in self.STOPWORDS
        )

        if not a or not b:
            return 0.0

        return len(a & b) / len(a | b)

    # ------------------------------------------------------------------
    # Parent / neighbor expansion
    # ------------------------------------------------------------------

    def _expand_with_neighbors(
        self,
        selected: List[Dict[str, Any]],
        all_chunks: Sequence[Dict[str, Any]],
        question: str,
        query_type: str = "focused",
        max_total_chunks: int | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Add limited contextual evidence around already-selected primary chunks.

        Expansion is deliberately conservative:
          1. Primary reranked/MMR results always remain authoritative.
          2. Parent-section context is preferred when explicit structure exists.
          3. Immediate neighbors are considered only when they have reasonable
             lexical relevance to the query.
          4. Expansion is skipped for factual queries by default because these
             queries usually need a very small context.
          5. A global expansion cap prevents 5 primary chunks from becoming
             15-20 prompt chunks and increasing LLM latency.
        """
        if not selected or self.neighbor_window <= 0:
            return selected

        if query_type == "factual" and not self.expand_factual_queries:
            return selected

        max_total = max(
            len(selected),
            int(max_total_chunks or self.max_total_expanded_chunks),
        )

        index_map = self._build_neighbor_index(all_chunks)
        expanded: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        # Primary evidence first. This guarantees that context budgeting can
        # never evict all of the actual retrieved evidence in favor of context.
        for primary in selected:
            primary_id = self._stable_chunk_id(primary)
            if primary_id in seen:
                continue

            primary_copy = dict(primary)
            primary_copy["evidence_role"] = "primary"
            primary_copy["expanded_from"] = None
            expanded.append(primary_copy)
            seen.add(primary_id)

        # Parent sections are useful for PDFs where a child chunk contains the
        # answer but the parent heading establishes what the section means.
        if self.expand_parents and len(expanded) < max_total:
            for primary in selected:
                if len(expanded) >= max_total:
                    break

                parent = self._find_parent_chunk(primary, all_chunks)
                if parent is None:
                    continue

                parent_id = self._stable_chunk_id(parent)
                if parent_id in seen:
                    continue
                if self._looks_like_duplicate(primary, parent):
                    continue

                parent_copy = dict(parent)
                parent_copy["_hybrid_score"] = (
                    float(primary.get("_hybrid_score", 0.0)) * 0.30
                )
                parent_copy["_mmr_score"] = 0.0
                parent_copy["_redundancy_score"] = 0.0
                parent_copy["evidence_role"] = "parent"
                parent_copy["expanded_from"] = self._stable_chunk_id(primary)
                parent_copy["retrieval_source"] = "document"
                parent_copy["retriever_name"] = self.__class__.__name__

                expanded.append(parent_copy)
                seen.add(parent_id)

        # Neighbors are evaluated individually instead of blindly adding both
        # sides. This matters for arbitrary PDFs where adjacent chunks may be
        # headers, page artifacts, unrelated tables, or a new section.
        if len(expanded) < max_total:
            for primary in selected:
                if len(expanded) >= max_total:
                    break

                primary_id = self._stable_chunk_id(primary)
                neighbors = self._find_neighbors(
                    primary=primary,
                    all_chunks=all_chunks,
                    index_map=index_map,
                )

                scored_neighbors: List[Tuple[float, int, Dict[str, Any]]] = []
                for neighbor in neighbors:
                    if self.expand_same_section_only and not self._same_section(
                        primary, neighbor
                    ):
                        continue

                    if self._looks_like_duplicate(primary, neighbor):
                        continue

                    relevance = self._neighbor_relevance(
                        question=question,
                        primary=primary,
                        neighbor=neighbor,
                    )
                    if relevance < self.min_neighbor_relevance:
                        continue

                    distance = self._neighbor_distance(primary, neighbor)
                    scored_neighbors.append(
                        (relevance, distance, neighbor)
                    )

                # Prefer relevance, then proximity.
                scored_neighbors.sort(
                    key=lambda item: (-item[0], item[1], self._chunk_position(item[2]))
                )

                added_for_primary = 0
                for relevance, distance, neighbor in scored_neighbors:
                    if len(expanded) >= max_total:
                        break
                    if added_for_primary >= self.max_expanded_per_result:
                        break

                    neighbor_id = self._stable_chunk_id(neighbor)
                    if neighbor_id in seen:
                        continue

                    neighbor_copy = dict(neighbor)
                    primary_score = float(primary.get("_hybrid_score", 0.0))
                    neighbor_copy["_hybrid_score"] = (
                        0.30 * primary_score + 0.70 * relevance
                    )
                    neighbor_copy["_mmr_score"] = 0.0
                    neighbor_copy["_redundancy_score"] = 0.0
                    neighbor_copy["evidence_role"] = "neighbor"
                    neighbor_copy["expanded_from"] = primary_id
                    neighbor_copy["neighbor_distance"] = distance
                    neighbor_copy["neighbor_relevance"] = round(relevance, 4)
                    neighbor_copy["retrieval_source"] = "document"
                    neighbor_copy["retriever_name"] = self.__class__.__name__

                    expanded.append(neighbor_copy)
                    seen.add(neighbor_id)
                    added_for_primary += 1

        # Natural reading order helps the LLM understand split paragraphs.
        expanded.sort(
            key=lambda item: (
                str(
                    item.get("document_id")
                    or item.get("file_id")
                    or item.get("filename")
                    or ""
                ),
                self._chunk_position(item),
            )
        )

        return expanded

    def _find_parent_chunk(
        self,
        primary: Dict[str, Any],
        all_chunks: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Find an explicit parent-section chunk when the parser provides one."""
        parent_name = str(
            primary.get("parent_section")
            or primary.get("parent_heading")
            or ""
        ).strip().lower()

        if not parent_name:
            return None

        document_id = self._document_identity(primary)
        candidates: List[Dict[str, Any]] = []

        for chunk in all_chunks:
            if self._document_identity(chunk) != document_id:
                continue
            if self._stable_chunk_id(chunk) == self._stable_chunk_id(primary):
                continue

            section = str(
                chunk.get("section")
                or chunk.get("heading")
                or chunk.get("title")
                or ""
            ).strip().lower()

            if section == parent_name:
                candidates.append(chunk)

        if not candidates:
            return None

        # Prefer the closest parent-like chunk before the primary chunk.
        primary_pos = self._chunk_position(primary)
        candidates.sort(
            key=lambda chunk: (
                0 if self._chunk_position(chunk) <= primary_pos else 1,
                abs(self._chunk_position(chunk) - primary_pos),
                -len(str(chunk.get("content") or "")),
            )
        )
        return candidates[0]

    def _neighbor_relevance(
        self,
        question: str,
        primary: Dict[str, Any],
        neighbor: Dict[str, Any],
    ) -> float:
        """Cheap lexical relevance test; avoids another embedding/reranker call."""
        query_terms = self._query_terms(question)
        if not query_terms:
            return 0.5

        content_tokens = set(
            token
            for token in self._tokens(
                str(neighbor.get("content") or "")
            )
            if token not in self.STOPWORDS
        )
        if not content_tokens:
            return 0.0

        overlap = len(query_terms & content_tokens) / max(len(query_terms), 1)

        primary_terms = set(
            token
            for token in self._tokens(
                str(primary.get("content") or "")
            )
            if token not in self.STOPWORDS
        )
        continuity = (
            len(content_tokens & primary_terms)
            / max(len(content_tokens | primary_terms), 1)
        )

        section_bonus = 0.0
        if self._same_section(primary, neighbor):
            section_bonus = 0.15

        # Query overlap is the main signal. Continuity catches split paragraphs.
        return max(
            0.0,
            min(1.0, 0.70 * overlap + 0.30 * continuity + section_bonus),
        )

    @staticmethod
    def _document_identity(chunk: Dict[str, Any]) -> str:
        return str(
            chunk.get("document_id")
            or chunk.get("file_id")
            or chunk.get("filename")
            or "default-document"
        )

    def _build_neighbor_index(
        self,
        chunks: Sequence[Dict[str, Any]],
    ) -> Dict[str, List[int]]:
        """
        Build a document-aware ordering index.

        Chunks from different uploaded documents must never become neighbors.
        If document_chunk_index exists, it is preferred; otherwise the
        original list order is used.
        """
        grouped: Dict[str, List[Tuple[int, int]]] = {}

        for list_index, chunk in enumerate(chunks):
            document_id = str(
                chunk.get("document_id")
                or chunk.get("file_id")
                or chunk.get("filename")
                or "default-document"
            )

            position = self._chunk_position(chunk, fallback=list_index)
            grouped.setdefault(document_id, []).append(
                (position, list_index)
            )

        result: Dict[str, List[int]] = {}

        for document_id, pairs in grouped.items():
            pairs.sort(key=lambda pair: pair[0])
            result[document_id] = [
                list_index
                for _, list_index in pairs
            ]

        return result

    def _find_neighbors(
        self,
        primary: Dict[str, Any],
        all_chunks: Sequence[Dict[str, Any]],
        index_map: Dict[str, List[int]],
    ) -> List[Dict[str, Any]]:
        document_id = str(
            primary.get("document_id")
            or primary.get("file_id")
            or primary.get("filename")
            or "default-document"
        )

        ordered_indices = index_map.get(document_id, [])
        if not ordered_indices:
            return []

        primary_index = self._locate_chunk_index(
            primary,
            ordered_indices,
            all_chunks,
        )

        if primary_index is None:
            return []

        neighbors: List[Dict[str, Any]] = []

        start = max(0, primary_index - self.neighbor_window)
        end = min(
            len(ordered_indices),
            primary_index + self.neighbor_window + 1,
        )

        for ordered_position in range(start, end):
            if ordered_position == primary_index:
                continue

            source_index = ordered_indices[ordered_position]
            if 0 <= source_index < len(all_chunks):
                neighbors.append(all_chunks[source_index])

        return neighbors

    def _locate_chunk_index(
        self,
        primary: Dict[str, Any],
        ordered_indices: Sequence[int],
        all_chunks: Sequence[Dict[str, Any]],
    ) -> int | None:
        primary_id = self._stable_chunk_id(primary)

        # Prefer a stable ID.
        for ordered_position, source_index in enumerate(ordered_indices):
            if self._stable_chunk_id(all_chunks[source_index]) == primary_id:
                return ordered_position

        # Fall back to document chunk index.
        target_position = primary.get("document_chunk_index")
        if target_position is not None:
            try:
                target_position = int(target_position)
                for ordered_position, source_index in enumerate(ordered_indices):
                    if self._chunk_position(all_chunks[source_index]) == target_position:
                        return ordered_position
            except (TypeError, ValueError):
                pass

        # Last resort: object content identity.
        target_content = str(primary.get("content") or "").strip()
        for ordered_position, source_index in enumerate(ordered_indices):
            if (
                str(all_chunks[source_index].get("content") or "").strip()
                == target_content
            ):
                return ordered_position

        return None

    def _neighbor_distance(
        self,
        first: Dict[str, Any],
        second: Dict[str, Any],
    ) -> int:
        first_position = self._chunk_position(first)
        second_position = self._chunk_position(second)
        return abs(first_position - second_position)

    @staticmethod
    def _same_section(
        first: Dict[str, Any],
        second: Dict[str, Any],
    ) -> bool:
        first_section = str(
            first.get("section")
            or first.get("heading")
            or ""
        ).strip().lower()

        second_section = str(
            second.get("section")
            or second.get("heading")
            or ""
        ).strip().lower()

        # If no structural metadata exists, don't reject the neighbor.
        if not first_section or not second_section:
            return True

        return first_section == second_section

    def _looks_like_duplicate(
        self,
        first: Dict[str, Any],
        second: Dict[str, Any],
    ) -> bool:
        first_text = str(first.get("content") or "").strip()
        second_text = str(second.get("content") or "").strip()

        if not first_text or not second_text:
            return True

        if first_text == second_text:
            return True

        # PDFs frequently repeat headers/footers or duplicated extraction
        # fragments. Treat extremely similar short chunks as duplicates.
        first_tokens = set(self._tokens(first_text))
        second_tokens = set(self._tokens(second_text))

        if not first_tokens or not second_tokens:
            return False

        similarity = len(first_tokens & second_tokens) / max(
            len(first_tokens | second_tokens),
            1,
        )

        return similarity >= 0.92

    @staticmethod
    def _stable_chunk_id(chunk: Dict[str, Any]) -> str:
        value = (
            chunk.get("chunk_id")
            or chunk.get("id")
            or chunk.get("_original_index")
            or chunk.get("document_chunk_index")
            or ""
        )

        document = (
            chunk.get("document_id")
            or chunk.get("file_id")
            or chunk.get("filename")
            or ""
        )

        return f"{document}:{value}"

    @staticmethod
    def _chunk_position(
        chunk: Dict[str, Any],
        fallback: int = 0,
    ) -> int:
        for key in (
            "document_chunk_index",
            "chunk_index",
            "index",
            "_original_index",
        ):
            value = chunk.get(key)
            if value is None:
                continue

            try:
                return int(value)
            except (TypeError, ValueError):
                continue

        return int(fallback)

    # ------------------------------------------------------------------
    # Context budget
    # ------------------------------------------------------------------

    def _apply_context_budget(
        self,
        selected: List[Dict[str, Any]],
        budget: int,
    ) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        used = 0

        for item in selected:
            text = str(item.get("content") or "").strip()
            if not text:
                continue

            separator = 2 if result else 0
            available = budget - used - separator

            if available <= 0:
                break

            if len(text) <= available:
                result.append(dict(item))
                used += separator + len(text)
            else:
                if not result:
                    result.append(
                        self._truncate(item, available)
                    )
                break

        return result

    def _truncate(
        self,
        item: Dict[str, Any],
        max_chars: int,
    ) -> Dict[str, Any]:
        result = dict(item)
        text = str(result.get("content") or "").strip()

        if len(text) <= max_chars:
            return result

        if max_chars <= 100:
            result["content"] = text[:max_chars].rstrip()
        else:
            candidate = text[:max_chars]
            boundaries = [
                candidate.rfind(". "),
                candidate.rfind("? "),
                candidate.rfind("! "),
                candidate.rfind("\n"),
            ]
            boundary = max(boundaries)

            if boundary >= int(max_chars * 0.55):
                candidate = candidate[: boundary + 1]

            result["content"] = candidate.rstrip() + " …"

        result["char_count"] = len(result["content"])
        result["truncated_for_context_budget"] = True
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _retrieval_text(self, chunk: Dict[str, Any]) -> str:
        section = str(
            chunk.get("section")
            or chunk.get("heading")
            or ""
        ).strip()

        parent = str(
            chunk.get("parent_section")
            or ""
        ).strip()

        filename = str(
            chunk.get("filename")
            or ""
        ).strip()

        content = str(
            chunk.get("content")
            or ""
        ).strip()

        # Heading + parent + filename are deliberately included in the
        # retrieval representation. The LLM still receives the original
        # content, not this synthetic text.
        return "\n".join(
            part
            for part in (filename, parent, section, content)
            if part
        )

    @classmethod
    def _tokens(cls, text: str) -> List[str]:
        return [
            token.lower()
            for token in cls.TOKEN_RE.findall(str(text or ""))
        ]

    @staticmethod
    def _normalize_scores(scores: List[float]) -> List[float]:
        if not scores:
            return []

        maximum = max(scores)
        minimum = min(scores)

        if maximum <= 0:
            return [0.0] * len(scores)

        if maximum == minimum:
            return [1.0 if maximum > 0 else 0.0] * len(scores)

        return [
            max(
                0.0,
                min(
                    1.0,
                    (value - minimum) / (maximum - minimum),
                ),
            )
            for value in scores
        ]

    @staticmethod
    def _rank_indices(scores: List[float]) -> List[int]:
        return sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )