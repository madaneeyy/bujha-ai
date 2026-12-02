from __future__ import annotations

"""
Embedding and cross-encoder model providers.

All retrieval code obtains models through this module so that one model
instance is shared by the whole process (important on small hosts such as
Render's 512 MB instances).

EMBEDDING_MODE:
    fastembed (default)
        all-MiniLM-L6-v2 through ONNX Runtime (``fastembed``). Free, runs on
        the server, no PyTorch. Produces the same vectors as the
        sentence-transformers model, so stored pgvector embeddings remain
        compatible.

    local
        sentence-transformers / PyTorch. Falls back to fastembed when
        sentence-transformers is not installed.

    remote
        Hugging Face Inference Providers (requires HF_TOKEN and paid credits
        once the free allowance is used). On the first failure the provider
        switches permanently to fastembed so the application keeps working.
"""

import os
import threading
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# fastembed publishes the same ms-marco cross-encoder as an ONNX export.
_FASTEMBED_RERANKER_MODELS = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/ms-marco-MiniLM-L-12-v2": "Xenova/ms-marco-MiniLM-L-12-v2",
    # int8 export of the same model: ~60 MB instead of ~109 MB and ~1.8x
    # faster on CPU; rankings agree closely with fp32 (Spearman >= 0.99 on
    # benchmark passages). Registered on first use, see below.
    "cross-encoder/ms-marco-MiniLM-L-6-v2-int8": "Xenova/ms-marco-MiniLM-L-6-v2-quantized",
}

QUANTIZED_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2-int8"


def _register_quantized_reranker() -> None:
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    name = _FASTEMBED_RERANKER_MODELS[QUANTIZED_RERANKER_MODEL_NAME]
    if name in {m["model"] for m in TextCrossEncoder.list_supported_models()}:
        return
    TextCrossEncoder.add_custom_model(
        model=name,
        sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
        model_file="onnx/model_quantized.onnx",
    )


def _onnx_threads() -> int:
    try:
        return max(1, int(os.getenv("ONNX_THREADS", "1")))
    except ValueError:
        return 1


def _fastembed_options() -> dict:
    options: dict = {
        "threads": _onnx_threads(),
        # The ONNX Runtime memory arena keeps the peak allocation of every
        # batch forever. Disabling it keeps memory flat (~360 MB instead of
        # growing towards 1 GB), which matters on 512 MB hosts.
        "enable_cpu_mem_arena": False,
    }
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH")
    if cache_dir:
        options["cache_dir"] = cache_dir
    return options


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _as_list(texts: str | Sequence[str]) -> List[str]:
    if isinstance(texts, str):
        return [texts]
    return [str(text) for text in texts]


class EmbeddingProvider(ABC):
    """
    Common interface for generating text embeddings.

    ``embed`` always returns L2-normalised float32 vectors with shape
    ``(number_of_texts, embedding_dimension)``.
    """

    name = "unknown"

    @abstractmethod
    def embed(
        self,
        texts: str | Sequence[str],
    ) -> np.ndarray:
        raise NotImplementedError


QUANTIZED_MODEL_NAME = "Xenova/all-MiniLM-L6-v2-quantized"


def _use_quantized_model() -> bool:
    return os.getenv("EMBEDDING_QUANTIZED", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _register_quantized_model() -> None:
    """Register the int8 ONNX export of all-MiniLM-L6-v2 with fastembed.

    Same model, ~4x smaller weights: it uses about 100 MB less peak memory
    than the fp32 export, which matters on 512 MB hosts. Its vectors have a
    mean cosine similarity of ~0.99 with the fp32 model.
    """
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    registered = {
        model["model"] for model in TextEmbedding.list_supported_models()
    }
    if QUANTIZED_MODEL_NAME in registered:
        return

    TextEmbedding.add_custom_model(
        model=QUANTIZED_MODEL_NAME,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf="Xenova/all-MiniLM-L6-v2"),
        dim=384,
        model_file="onnx/model_quantized.onnx",
    )


class FastEmbedProvider(EmbeddingProvider):
    """all-MiniLM-L6-v2 through ONNX Runtime. Free and PyTorch-free.

    Uses the int8-quantized export by default (EMBEDDING_QUANTIZED=true);
    set EMBEDDING_QUANTIZED=false for the full-precision export.
    """

    name = "fastembed"

    def __init__(self, batch_size: int = 8) -> None:
        from fastembed import TextEmbedding

        if _use_quantized_model():
            _register_quantized_model()
            self.MODEL_NAME = QUANTIZED_MODEL_NAME
        else:
            self.MODEL_NAME = EMBEDDING_MODEL_NAME

        print(f"Loading fastembed embedding model: {self.MODEL_NAME}")
        self.model = TextEmbedding(self.MODEL_NAME, **_fastembed_options())
        # all-MiniLM-L6-v2 is used with a 256-token limit (its
        # sentence-transformers max_seq_length). The Xenova export ships a
        # 512-token tokenizer config, which doubles activation memory on long
        # texts and changes the embeddings, so enforce 256 explicitly.
        try:
            self.model.model.tokenizer.enable_truncation(max_length=256)
        except Exception as exc:
            print(f"Could not set tokenizer truncation: {exc}")
        # Small batches keep the activation memory spike low.
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()

    def embed(
        self,
        texts: str | Sequence[str],
    ) -> np.ndarray:
        items = _as_list(texts)
        if not items:
            return np.zeros((0, 384), dtype=np.float32)

        # ONNX sessions are thread-safe, but serialising calls keeps peak
        # memory predictable when several requests embed at once.
        with self._lock:
            vectors = list(self.model.embed(items, batch_size=self.batch_size))

        return _normalize_rows(np.asarray(vectors, dtype=np.float32))


class LocalEmbeddingProvider(EmbeddingProvider):
    """sentence-transformers / PyTorch provider for local development."""

    name = "sentence-transformers"
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading local embedding model: {self.MODEL_NAME}")
        self.model = SentenceTransformer(self.MODEL_NAME)

    def embed(
        self,
        texts: str | Sequence[str],
    ) -> np.ndarray:
        items = _as_list(texts)
        embeddings = self.model.encode(
            items,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _normalize_rows(embeddings)


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """Remote embedding provider using Hugging Face Inference Providers."""

    name = "huggingface-inference"
    MODEL_NAME = EMBEDDING_MODEL_NAME

    def __init__(
        self,
        token: str | None = None,
    ) -> None:
        from huggingface_hub import InferenceClient

        self.token = token or os.getenv("HF_TOKEN")

        if not self.token:
            raise RuntimeError(
                "HF_TOKEN is not set. "
                "Add your Hugging Face access token "
                "to the environment variables."
            )

        self.client = InferenceClient(
            provider="hf-inference",
            api_key=self.token,
        )

    def embed(
        self,
        texts: str | Sequence[str],
    ) -> np.ndarray:
        result = self.client.feature_extraction(
            text=texts,
            model=self.MODEL_NAME,
        )
        return _normalize_rows(np.asarray(result, dtype=np.float32))


class FallbackEmbeddingProvider(EmbeddingProvider):
    """
    Try a primary provider and permanently switch to a fallback after the
    first failure (for example Hugging Face returning 402 once the free
    inference credits are exhausted).
    """

    def __init__(self, primary_factory, fallback_factory) -> None:
        self._primary_factory = primary_factory
        self._fallback_factory = fallback_factory
        self._primary: Optional[EmbeddingProvider] = None
        self._fallback: Optional[EmbeddingProvider] = None
        self._use_fallback = False
        self._lock = threading.Lock()

    @property
    def name(self) -> str:  # type: ignore[override]
        if self._use_fallback:
            return f"{getattr(self._fallback, 'name', 'fallback')} (fallback)"
        return getattr(self._primary, "name", "primary")

    def _get_fallback(self) -> EmbeddingProvider:
        with self._lock:
            if self._fallback is None:
                self._fallback = self._fallback_factory()
            return self._fallback

    def embed(
        self,
        texts: str | Sequence[str],
    ) -> np.ndarray:
        if not self._use_fallback:
            try:
                if self._primary is None:
                    self._primary = self._primary_factory()
                return self._primary.embed(texts)
            except Exception as exc:
                print(
                    "Primary embedding provider failed "
                    f"({type(exc).__name__}: {str(exc)[:200]}). "
                    "Switching to fastembed."
                )
                self._use_fallback = True

        return self._get_fallback().embed(texts)


def _local_or_fastembed() -> EmbeddingProvider:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        print("sentence-transformers is not installed; using fastembed.")
        return FastEmbedProvider()
    return LocalEmbeddingProvider()


_provider_lock = threading.Lock()
_provider: Optional[EmbeddingProvider] = None


def create_embedding_provider() -> EmbeddingProvider:
    """
    Return the process-wide embedding provider selected by EMBEDDING_MODE.

    The provider is created once and shared, so the model is loaded at most
    once per process no matter how many retrievers ask for it.
    """
    global _provider

    if _provider is not None:
        return _provider

    with _provider_lock:
        if _provider is not None:
            return _provider

        mode = os.getenv("EMBEDDING_MODE", "fastembed").strip().lower()

        if mode in {"fastembed", "onnx"}:
            print("Using fastembed embedding provider.")
            _provider = FastEmbedProvider()
        elif mode == "local":
            print("Using local embedding provider.")
            _provider = _local_or_fastembed()
        elif mode == "remote":
            print(
                "Using remote Hugging Face embedding provider "
                "with fastembed fallback."
            )
            _provider = FallbackEmbeddingProvider(
                HuggingFaceEmbeddingProvider,
                FastEmbedProvider,
            )
        else:
            raise ValueError(
                f"Unsupported EMBEDDING_MODE: {mode}. "
                "Use 'fastembed', 'local' or 'remote'."
            )

        return _provider


# ----------------------------------------------------------------------
# Cross-encoder reranker
# ----------------------------------------------------------------------


class FastEmbedCrossEncoder:
    """
    Minimal CrossEncoder-compatible wrapper around fastembed.

    Exposes ``predict(pairs, batch_size=..., show_progress_bar=...)`` so it
    can replace ``sentence_transformers.CrossEncoder`` without other changes.
    """

    def __init__(self, model_name: str = RERANKER_MODEL_NAME) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if model_name == QUANTIZED_RERANKER_MODEL_NAME:
            _register_quantized_reranker()
        onnx_name = _FASTEMBED_RERANKER_MODELS.get(model_name, model_name)
        print(f"Loading fastembed reranker: {onnx_name}")
        self.model = TextCrossEncoder(onnx_name, **_fastembed_options())
        self._lock = threading.Lock()

    def predict(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
        **_: Any,
    ) -> List[float]:
        pairs = list(pairs)
        if not pairs:
            return []

        with self._lock:
            scores = list(
                self.model.rerank_pairs(
                    [(str(q), str(d)) for q, d in pairs],
                    batch_size=max(1, int(batch_size)),
                )
            )
        return [float(score) for score in scores]


_reranker_lock = threading.Lock()
_rerankers: dict = {}


def create_cross_encoder(model_name: str = RERANKER_MODEL_NAME):
    """
    Return a shared cross-encoder. fastembed (ONNX) is preferred; the
    sentence-transformers CrossEncoder is used only when fastembed is
    unavailable.
    """
    with _reranker_lock:
        if model_name in _rerankers:
            return _rerankers[model_name]

        try:
            model = FastEmbedCrossEncoder(model_name)
        except ImportError:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)

        _rerankers[model_name] = model
        return model
