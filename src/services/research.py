from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import re

from src.collectors.arxiv import (
    research_paper_to_item,
    search_arxiv,
)

from src.collectors.github import (
    github_repository_to_item,
    search_github_repositories,
)

from src.collectors.openalex import (
    search_openalex_arxiv,
    search_openalex_works,
)

from src.collectors.huggingface import (
    huggingface_model_to_item,
    search_huggingface_models,
)

from src.collectors.paperswithcode import (
    paperswithcode_paper_to_item,
    search_paperswithcode_papers,
)

from src.models.research import ResearchItem

from src.services.relevance import RelevanceScorer
from src.services.semantic_search import SemanticSearch


logger = logging.getLogger(__name__)


class ResearchService:

    # =============================================================
    # VALID OPTIONS
    # =============================================================

    VALID_SOURCES = {
        "arxiv",
        "openalex",
        "github",
        "paperswithcode",
        "huggingface",
    }

    VALID_SORT_OPTIONS = {
        "relevance",
        "published",
        "updated",
        "citations",
    }

    VALID_SEARCH_MODES = {
        "keyword",
        "semantic",
        "hybrid",
    }

    # =============================================================
    # SEARCH
    # =============================================================

    def search(
        self,
        query: str,
        sources: list[str] | None = None,
        arxiv_limit: int = 20,
        github_limit: int = 20,
        paperswithcode_limit: int = 20,
        huggingface_limit: int = 20,
        sort_by: str = "relevance",
        search_mode: str = "keyword",
        openalex_limit: int = 40,
        open_access_only: bool = False,
        from_year: int | None = None,
    ) -> list[ResearchItem]:
        """
        Search across the selected research sources.

        Pipeline:

        1. Validate input
        2. Collect results
        3. Normalize results
        4. Deduplicate results
        5. Sort/rank results
        6. Return final results

        Search modes:

        - keyword
        - semantic
        - hybrid
        """

        # ---------------------------------------------------------
        # Validate query
        # ---------------------------------------------------------

        if not query.strip():
            raise ValueError(
                "query must not be empty"
            )

        # ---------------------------------------------------------
        # Validate sorting option
        # ---------------------------------------------------------

        if sort_by not in self.VALID_SORT_OPTIONS:
            raise ValueError(
                f"unknown sort option: {sort_by}"
            )

        # ---------------------------------------------------------
        # Validate search mode
        # ---------------------------------------------------------

        if search_mode not in self.VALID_SEARCH_MODES:
            raise ValueError(
                f"unknown search mode: {search_mode}"
            )

        # ---------------------------------------------------------
        # Determine selected sources
        # ---------------------------------------------------------

        if sources is None:

            selected_sources = self.VALID_SOURCES

        else:

            unknown_sources = (
                set(sources)
                - self.VALID_SOURCES
            )

            if unknown_sources:
                raise ValueError(
                    f"unknown source: "
                    f"{sorted(unknown_sources)[0]}"
                )

            selected_sources = set(sources)

        # ---------------------------------------------------------
        # Collect from every selected source in parallel. Each source
        # is independent and network bound (arXiv alone can take
        # 15-30 s), so running them sequentially made searches slow.
        # A failing source is logged and contributes no results.
        # ---------------------------------------------------------

        def collect_arxiv() -> list[ResearchItem]:
            # OpenAlex first: the arXiv API (export.arxiv.org) blocks or
            # rate-limits shared cloud IPs (HTTP 403/429). OpenAlex indexes
            # arXiv and returns the same papers; the arXiv API remains a
            # fallback if OpenAlex fails or its daily budget runs out.
            try:
                papers = search_openalex_arxiv(
                    query=query,
                    max_results=arxiv_limit,
                )
            except Exception as exc:
                logger.warning(
                    "OpenAlex arXiv search failed (%s: %s); "
                    "falling back to the arXiv API",
                    type(exc).__name__,
                    exc,
                )
                papers = search_arxiv(
                    search_query=query,
                    max_results=arxiv_limit,
                )
            return [research_paper_to_item(paper) for paper in papers]

        def collect_openalex() -> list[ResearchItem]:
            return search_openalex_works(
                query=query,
                max_results=openalex_limit,
                open_access_only=open_access_only,
                from_year=from_year,
                # "Most cited": ask OpenAlex for the most-cited matching
                # papers rather than re-sorting the most relevant ones.
                sort="cited_by_count:desc" if sort_by == "citations" else None,
            )

        def collect_github() -> list[ResearchItem]:
            repositories = search_github_repositories(
                query=query,
                per_page=github_limit,
            )
            return [
                github_repository_to_item(repository)
                for repository in repositories
            ]

        def collect_paperswithcode() -> list[ResearchItem]:
            papers = search_paperswithcode_papers(
                query=query,
                length=paperswithcode_limit,
            )
            return [paperswithcode_paper_to_item(paper) for paper in papers]

        def collect_huggingface() -> list[ResearchItem]:
            models = search_huggingface_models(
                search=query,
                limit=huggingface_limit,
            )
            return [huggingface_model_to_item(model) for model in models]

        collectors = [
            ("arxiv", "ArXiv", collect_arxiv),
            ("openalex", "OpenAlex", collect_openalex),
            ("github", "GitHub", collect_github),
            ("paperswithcode", "PapersWithCode", collect_paperswithcode),
            ("huggingface", "Hugging Face", collect_huggingface),
        ]
        active = [
            (label, collect)
            for source, label, collect in collectors
            if source in selected_sources
        ]

        results: list[ResearchItem] = []

        with ThreadPoolExecutor(max_workers=max(1, len(active))) as pool:
            futures = [
                (label, pool.submit(collect))
                for label, collect in active
            ]

            # Results are gathered in a fixed source order so that
            # deduplication ("first item wins") stays deterministic.
            for label, future in futures:
                try:
                    results.extend(future.result())
                except Exception:
                    logger.exception(
                        "%s search failed for query=%r",
                        label,
                        query,
                    )

        # =========================================================
        # DEDUPLICATION
        # =========================================================

        deduplicated_results = (
            self._deduplicate_results(
                results
            )
        )

        # =========================================================
        # DATE SORTING
        # =========================================================

        if sort_by == "published":

            return self._sort_by_date(
                deduplicated_results,
                field="published",
            )

        if sort_by == "updated":

            return self._sort_by_date(
                deduplicated_results,
                field="updated",
            )

        if sort_by == "citations":

            return self._sort_by_citations(
                deduplicated_results,
            )

        # =========================================================
        # RELEVANCE
        # =========================================================

        return self._rank_by_search_mode(
            query=query,
            results=deduplicated_results,
            search_mode=search_mode,
        )

    # =============================================================
    # SEARCH MODE RANKING
    # =============================================================

    @classmethod
    def _rank_by_search_mode(
        cls,
        query: str,
        results: list[ResearchItem],
        search_mode: str,
    ) -> list[ResearchItem]:

        if not results:
            return []

        if search_mode not in {"keyword", "semantic", "hybrid"}:
            raise ValueError(
                f"unsupported search mode: "
                f"{search_mode}"
            )

        if search_mode != "keyword":
            # Semantic ranking depends on an embedding model. If it is
            # unavailable (model download failure, out of memory, remote
            # provider out of credits, ...), degrade to keyword ranking
            # instead of failing the whole search.
            try:
                return cls._rank_semantic_modes(
                    query=query,
                    results=results,
                    search_mode=search_mode,
                )
            except Exception:
                logger.exception(
                    "Semantic ranking failed; falling back to keyword "
                    "ranking for query=%r",
                    query,
                )

        return RelevanceScorer.rank(
            query,
            results,
        )

    @classmethod
    def _rank_semantic_modes(
        cls,
        query: str,
        results: list[ResearchItem],
        search_mode: str,
    ) -> list[ResearchItem]:

        # ---------------------------------------------------------
        # Keyword search
        # ---------------------------------------------------------

        if search_mode == "keyword":

            return RelevanceScorer.rank(
                query,
                results,
            )

        # ---------------------------------------------------------
        # Semantic search
        # ---------------------------------------------------------

        if search_mode == "semantic":

            semantic_scores = (
                SemanticSearch.score(
                    query,
                    results,
                )
            )

            ranked = list(
                zip(
                    results,
                    semantic_scores,
                )
            )

            ranked.sort(
                key=lambda item: item[1],
                reverse=True,
            )

            return [
                result
                for result, _ in ranked
            ]

        # ---------------------------------------------------------
        # Hybrid search
        # ---------------------------------------------------------

        if search_mode == "hybrid":

            return cls._hybrid_rank(
                query=query,
                results=results,
            )

        raise ValueError(
            f"unsupported search mode: "
            f"{search_mode}"
        )

    # =============================================================
    # HYBRID RANKING
    # =============================================================

    @classmethod
    def _hybrid_rank(
        cls,
        query: str,
        results: list[ResearchItem],
        keyword_weight: float = 0.4,
        semantic_weight: float = 0.6,
    ) -> list[ResearchItem]:

        if not results:
            return []

        # ---------------------------------------------------------
        # Keyword ranking
        # ---------------------------------------------------------

        keyword_ranked = (
            RelevanceScorer.rank(
                query,
                results,
            )
        )

        # ---------------------------------------------------------
        # Convert keyword ranking into
        # normalized positional scores.
        #
        # First result = 1.0
        # Last result = 0.0
        # ---------------------------------------------------------

        keyword_scores: dict[str, float] = {}

        total = len(keyword_ranked)

        for index, result in enumerate(
            keyword_ranked
        ):

            if total == 1:

                score = 1.0

            else:

                score = (
                    1.0
                    - (
                        index
                        / (total - 1)
                    )
                )

            keyword_scores[
                cls._result_identity(result)
            ] = score

        # ---------------------------------------------------------
        # Semantic scores
        # ---------------------------------------------------------

        semantic_values = (
            SemanticSearch.score(
                query,
                results,
            )
        )

        semantic_scores = {
            cls._result_identity(result): score
            for result, score in zip(
                results,
                semantic_values,
            )
        }

        # ---------------------------------------------------------
        # Combine keyword + semantic scores
        #
        # Hybrid score:
        #
        # 40% keyword
        # 60% semantic
        # ---------------------------------------------------------

        hybrid_results = []

        for result in results:

            identity = (
                cls._result_identity(result)
            )

            keyword_score = (
                keyword_scores.get(
                    identity,
                    0.0,
                )
            )

            semantic_score = (
                semantic_scores.get(
                    identity,
                    0.0,
                )
            )

            hybrid_score = (
                keyword_weight
                * keyword_score
                +
                semantic_weight
                * semantic_score
            )

            hybrid_results.append(
                (
                    result,
                    hybrid_score,
                )
            )

        # ---------------------------------------------------------
        # Highest hybrid score first
        # ---------------------------------------------------------

        hybrid_results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            result
            for result, _ in hybrid_results
        ]

    # =============================================================
    # RESULT IDENTITY
    # =============================================================

    @staticmethod
    def _result_identity(
        result: ResearchItem,
    ) -> str:

        return (
            f"{result.source}:"
            f"{result.id}:"
            f"{result.url}"
        )

    # =============================================================
    # DATE SORTING
    # =============================================================

    @staticmethod
    def _sort_by_citations(
        results: list[ResearchItem],
    ) -> list[ResearchItem]:
        """Most-cited papers first. Results without a citation count
        (repositories, models, arXiv-only preprints) follow in their
        original order."""

        def citations(result: ResearchItem) -> int | None:
            value = (result.metadata or {}).get("cited_by_count")
            return int(value) if isinstance(value, (int, float)) else None

        cited = [r for r in results if citations(r) is not None]
        uncited = [r for r in results if citations(r) is None]
        cited.sort(key=lambda r: citations(r) or 0, reverse=True)
        return cited + uncited

    @staticmethod
    def _sort_by_date(
        results: list[ResearchItem],
        field: str,
    ) -> list[ResearchItem]:

        def normalize_date(
            value,
        ) -> datetime | None:

            if value is None:
                return None

            # -----------------------------------------------------
            # Already a datetime
            # -----------------------------------------------------

            if isinstance(
                value,
                datetime,
            ):

                if value.tzinfo is None:

                    return value.replace(
                        tzinfo=timezone.utc
                    )

                return value.astimezone(
                    timezone.utc
                )

            # -----------------------------------------------------
            # String date
            # -----------------------------------------------------

            if isinstance(
                value,
                str,
            ):

                value = value.strip()

                if not value:
                    return None

                try:

                    parsed = (
                        datetime.fromisoformat(
                            value.replace(
                                "Z",
                                "+00:00",
                            )
                        )
                    )

                except ValueError:

                    return None

                if parsed.tzinfo is None:

                    return parsed.replace(
                        tzinfo=timezone.utc
                    )

                return parsed.astimezone(
                    timezone.utc
                )

            return None

        dated_results: list[
            tuple[ResearchItem, datetime]
        ] = []

        undated_results: list[
            ResearchItem
        ] = []

        for result in results:

            value = getattr(
                result,
                field,
                None,
            )

            normalized = normalize_date(
                value
            )

            if normalized is None:

                undated_results.append(
                    result
                )

            else:

                dated_results.append(
                    (
                        result,
                        normalized,
                    )
                )

        # ---------------------------------------------------------
        # Newest first
        # ---------------------------------------------------------

        dated_results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            result
            for result, _ in dated_results
        ] + undated_results

    # =============================================================
    # DEDUPLICATION
    # =============================================================

    @staticmethod
    def _deduplicate_results(
        results: list[ResearchItem],
    ) -> list[ResearchItem]:

        unique_results: list[
            ResearchItem
        ] = []

        # key -> index of the kept result in unique_results
        seen_keys: dict[str, int] = {}

        for result in results:

            keys = (
                ResearchService
                ._deduplication_keys(
                    result
                )
            )

            duplicate_of = next(
                (
                    seen_keys[key]
                    for key in keys
                    if key in seen_keys
                ),
                None,
            )

            # -----------------------------------------------------
            # Keep unique result
            # -----------------------------------------------------

            if duplicate_of is None:
                seen_keys.update(
                    {key: len(unique_results) for key in keys}
                )
                unique_results.append(result)
                continue

            # -----------------------------------------------------
            # Duplicate: keep the richer record. An OpenAlex paper
            # carries venue, citation count and open-access data that
            # the arXiv record of the same paper lacks, so it replaces
            # the arXiv copy (its arXiv ID stays in metadata).
            # -----------------------------------------------------

            kept = unique_results[duplicate_of]

            if (
                result.source == "openalex"
                and kept.source == "arxiv"
            ):
                unique_results[duplicate_of] = result

            seen_keys.update(
                {key: duplicate_of for key in keys}
            )

        return unique_results

    # =============================================================
    # DEDUPLICATION KEYS
    # =============================================================

    @staticmethod
    def _deduplication_keys(
        result: ResearchItem,
    ) -> set[str]:

        keys: set[str] = set()

        # ---------------------------------------------------------
        # Research ID
        # ---------------------------------------------------------

        raw_id = str(
            result.id
        ).strip().lower()

        if raw_id:

            normalized_id = raw_id

            # -----------------------------------------------------
            # Normalize arXiv IDs
            # -----------------------------------------------------

            if normalized_id.startswith(
                "arxiv-"
            ):

                normalized_id = (
                    normalized_id.removeprefix(
                        "arxiv-"
                    )
                )

            if normalized_id.startswith(
                "arxiv:"
            ):

                normalized_id = (
                    normalized_id.removeprefix(
                        "arxiv:"
                    )
                )

            # Unversioned arXiv IDs: 2305.06983v2 == 2305.06983.
            normalized_id = re.sub(
                r"^(\d{4}\.\d{4,5})v\d+$",
                r"\1",
                normalized_id,
            )

            keys.add(
                f"research-id:"
                f"{normalized_id}"
            )

        # ---------------------------------------------------------
        # Cross-provider identity: the same paper from arXiv and
        # OpenAlex (or a journal version of an arXiv preprint).
        # ---------------------------------------------------------

        metadata = result.metadata or {}

        arxiv_id = str(metadata.get("arxiv_id") or "").strip().lower()
        if arxiv_id:
            keys.add(f"research-id:{arxiv_id}")

        doi = str(metadata.get("doi") or "").strip().lower()
        if doi:
            keys.add(f"doi:{doi.removeprefix('https://doi.org/')}")

        # ---------------------------------------------------------
        # URL
        # ---------------------------------------------------------

        raw_url = str(
            result.url
        ).strip().lower()

        if raw_url:

            normalized_url = (
                raw_url.rstrip("/")
            )

            keys.add(
                f"url:{normalized_url}"
            )

        # ---------------------------------------------------------
        # Source + ID
        # ---------------------------------------------------------

        if raw_id and result.source:

            keys.add(
                f"source-id:"
                f"{result.source.strip().lower()}:"
                f"{raw_id}"
            )

        return keys