"""Hybrid retrieval over the legal corpus: BM25 + dense embeddings, merged with RRF."""

import hashlib
import re
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from src.config import PROJECT_ROOT, Settings
from src.corpus import LegalChunk, normalize
from src.llm_client import LLMClientError, call_with_retry, create_genai_client
from src.schemas import RetrievedChunk

CACHE_PATH = PROJECT_ROOT / "data" / "embeddings_cache.npz"
EMBEDDING_DIM = 768
MAX_EMBED_BATCH = 100
RRF_K = 60

RetrievalMode = Literal["bm25", "dense", "hybrid"]
TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class Embedder(Protocol):
    def embed(self, texts: Sequence[str], task: TaskType, persist: bool = False) -> np.ndarray:
        """Return one row per text. `persist` allows the vectors to be cached on disk."""
        ...


def tokenize(text: str) -> list[str]:
    """Syllables plus adjacent pairs, because most Vietnamese words have two syllables.

    "tiền cọc" yields tiền, cọc, tiền_cọc. This needs no word-segmentation dependency.
    """
    tokens: list[str] = []
    for phrase in re.split(r"[^\w\s]+", normalize(text)):
        syllables = phrase.split()
        tokens += syllables
        tokens += [f"{a}_{b}" for a, b in zip(syllables, syllables[1:], strict=False)]
    return tokens


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum of 1 / (k + rank), with ranks starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return scores


class GeminiEmbedder:
    """Gemini embeddings with a disk cache.

    Cache keys are SHA-256 hashes of model, dimension, task and text, so editing a chunk or
    changing the model invalidates its entry. Source text is never written to the cache.
    """

    def __init__(
        self,
        settings: Settings,
        client: genai.Client | None = None,
        cache_path: Path = CACHE_PATH,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = settings.gemini_embedding_model
        self._max_retries = settings.max_retries
        self._sleep = sleep
        self._cache_path = cache_path
        self._cache = self._load_cache()
        self._client = client or create_genai_client(settings)

    def embed(self, texts: Sequence[str], task: TaskType, persist: bool = False) -> np.ndarray:
        keys = [self._key(text, task) for text in texts]
        missing = {key: t for key, t in zip(keys, texts, strict=True) if key not in self._cache}
        fresh: dict[str, np.ndarray] = {}
        pending = list(missing.items())
        for start in range(0, len(pending), MAX_EMBED_BATCH):
            batch = pending[start : start + MAX_EMBED_BATCH]
            vectors = self._request([text for _, text in batch], task)
            fresh.update(zip((key for key, _ in batch), vectors, strict=True))
        if persist and fresh:
            self._cache.update(fresh)
            self._save_cache()
        return np.stack([fresh[key] if key in fresh else self._cache[key] for key in keys])

    def _key(self, text: str, task: TaskType) -> str:
        return hashlib.sha256(
            "\x00".join([self._model, str(EMBEDDING_DIM), task, text]).encode()
        ).hexdigest()

    def _request(self, texts: list[str], task: TaskType) -> np.ndarray:
        config = types.EmbedContentConfig(task_type=task, output_dimensionality=EMBEDDING_DIM)
        response, _ = call_with_retry(
            lambda: self._client.models.embed_content(
                model=self._model, contents=texts, config=config
            ),
            self._max_retries,
            self._sleep,
        )
        vectors = [e.values for e in response.embeddings or []]
        # Some newer embedding models merge a list into a single vector.
        if len(vectors) != len(texts) or any(len(v or []) != EMBEDDING_DIM for v in vectors):
            raise LLMClientError(
                f"{self._model} did not return one {EMBEDDING_DIM}-dimension vector per text."
            )
        return np.array(vectors, dtype=np.float32)

    def _load_cache(self) -> dict[str, np.ndarray]:
        try:
            with np.load(self._cache_path, allow_pickle=False) as data:
                return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return {}  # a damaged cache is rebuilt

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            keys=np.array(list(self._cache)),
            vectors=np.stack(list(self._cache.values())),
        )
        temporary.replace(self._cache_path)


class HashingEmbedder:
    """Deterministic offline stand-in for tests and dry runs: hashed character trigrams.

    It only captures spelling overlap, so its scores say nothing about Gemini embeddings.
    """

    def embed(self, texts: Sequence[str], task: TaskType, persist: bool = False) -> np.ndarray:
        vectors = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            padded = f"  {normalize(text)}  "
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i : i + 3].encode(), usedforsecurity=False).digest()
                vectors[row, int.from_bytes(digest[:4], "big") % EMBEDDING_DIM] += 1
        return vectors


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _document_text(chunk: LegalChunk) -> str:
    return f"{chunk.article_ref}. {'; '.join(chunk.keywords)}. {chunk.text}"


class HybridRetriever:
    """Ranks chunks for a query. Without an embedder only the "bm25" mode is available."""

    def __init__(self, corpus: Sequence[LegalChunk], embedder: Embedder | None = None) -> None:
        self._corpus = list(corpus)
        self._embedder = embedder
        documents = [_document_text(chunk) for chunk in self._corpus]
        self._bm25 = BM25Okapi([tokenize(d) for d in documents])
        self._doc_vectors = (
            _unit(embedder.embed(documents, "RETRIEVAL_DOCUMENT", persist=True))
            if embedder
            else None
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        persist_query: bool = False,
    ) -> list[RetrievedChunk]:
        return self._top(self._score([query], mode, persist_query)[0], top_k)

    def search_contract(
        self, clauses: Sequence[str], top_k: int, mode: RetrievalMode = "hybrid"
    ) -> list[RetrievedChunk]:
        """Search per clause and keep each chunk's best score.

        One query for a whole contract would average its topics and miss a single unfair clause.
        """
        best: dict[int, float] = {}
        total: dict[int, float] = {}
        for scores in self._score(clauses, mode):
            for index, score in scores.items():
                best[index] = max(score, best.get(index, 0.0))
                total[index] = total.get(index, 0.0) + score
        # RRF scores tie often (every clause has a rank 1), so relevance to other clauses decides.
        return self._top(best, top_k, total)

    def _score(
        self, queries: Sequence[str], mode: RetrievalMode, persist: bool = False
    ) -> list[dict[int, float]]:
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unknown retrieval mode: {mode!r}")
        rankings: list[list[list[int]]] = [[] for _ in queries]
        if mode != "dense":
            for ranking, query in zip(rankings, queries, strict=True):
                ranking.append(self._rank(self._bm25.get_scores(tokenize(query))))
        if mode != "bm25":
            if self._embedder is None or self._doc_vectors is None:
                raise ValueError(f"Retrieval mode {mode!r} needs an embedder.")
            vectors = _unit(self._embedder.embed(queries, "RETRIEVAL_QUERY", persist))
            for ranking, similarities in zip(rankings, vectors @ self._doc_vectors.T, strict=True):
                ranking.append(self._rank(similarities))
        return [rrf_fuse(r) for r in rankings]

    @staticmethod
    def _rank(scores: np.ndarray) -> list[int]:
        """Indices by descending score, dropping zero-evidence items; ties keep corpus order."""
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def _top(
        self, scores: dict[int, float], top_k: int, tie_break: dict[int, float] | None = None
    ) -> list[RetrievedChunk]:
        second = tie_break or {}
        ordered = sorted(
            scores.items(), key=lambda item: (-item[1], -second.get(item[0], 0.0), item[0])
        )[:top_k]
        return [
            RetrievedChunk(
                chunk_id=self._corpus[i].chunk_id,
                article_ref=self._corpus[i].article_ref,
                text=self._corpus[i].text,
                score=score,
            )
            for i, score in ordered
        ]
