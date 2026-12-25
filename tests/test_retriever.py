import json

import numpy as np
import pytest
from google.genai import types

from src.config import Settings
from src.corpus import CORPUS_PATH, CorpusError, load_corpus, parse_article_ref
from src.llm_client import LLMClientError
from src.retriever import (
    EMBEDDING_DIM,
    RRF_K,
    GeminiEmbedder,
    HashingEmbedder,
    HybridRetriever,
    rrf_fuse,
    tokenize,
)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def retriever(corpus):
    return HybridRetriever(corpus, HashingEmbedder())


# --- Corpus ---


def test_corpus_covers_the_required_law(corpus):
    assert 18 <= len(corpus) <= 25
    required = {
        "luật nhà ở 2023": {"163", "170", "171", "172"},
        "bộ luật dân sự 2015": {"117", "328", "472", "473", "474", "479", "481", "482"},
        "thông tư 60/2025/tt-bct": {"12"},
        "hiến pháp 2013": {"22"},
        "luật cư trú 2020": {"27"},
    }
    refs = [parse_article_ref(c.article_ref) for c in corpus]
    for law, articles in required.items():
        assert articles <= {r.article for r in refs if r.law == law}
    assert {r.clause for r in refs if r.article == "172"} == {"1", "2", "3", "4"}
    assert all("không phải cơ sở dữ liệu pháp luật chính thức" in c.note for c in corpus)


@pytest.mark.parametrize("field", ["chunk_id", "article_ref"])
def test_duplicate_corpus_entries_are_rejected(tmp_path, field):
    first, second = CORPUS_PATH.read_text(encoding="utf-8").splitlines()[1:3]
    clone = json.loads(second) | {field: json.loads(first)[field]}
    path = tmp_path / "corpus.jsonl"
    path.write_text(f"{first}\n{json.dumps(clone)}\n", encoding="utf-8")
    with pytest.raises(CorpusError, match=f"Duplicate {field}"):
        load_corpus(path)


def test_corpus_rejects_a_reference_to_another_law(tmp_path):
    entry = json.loads(CORPUS_PATH.read_text(encoding="utf-8").splitlines()[0])
    path = tmp_path / "corpus.jsonl"
    path.write_text(json.dumps(entry | {"article_ref": "Điều 163 Luật Nhà ở 2014"}), "utf-8")
    with pytest.raises(CorpusError, match="different law"):
        load_corpus(path)


# --- Ranking ---


def test_tokenize_adds_syllable_pairs_within_a_phrase():
    assert tokenize("Tiền cọc, CCCD") == ["tiền", "cọc", "tiền_cọc", "cccd"]


def test_rrf_scores_match_the_formula():
    scores = rrf_fuse([[7, 8], [8, 9]])
    assert scores[7] == pytest.approx(1 / (RRF_K + 1))
    assert scores[8] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert max(scores, key=scores.get) == 8  # found by both rankers


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_finds_the_deposit_article(retriever, mode):
    hits = retriever.search("tiền đặt cọc được trả lại khi nào", top_k=5, mode=mode)
    assert len(hits) == 5
    assert "BLDS2015_D328_K2" in [h.chunk_id for h in hits]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_hybrid_is_the_fusion_of_both_rankings(corpus, retriever):
    query = "chủ nhà tự ý vào phòng"
    order = [c.chunk_id for c in corpus]
    rankings = [
        [order.index(h.chunk_id) for h in retriever.search(query, len(order), mode)]
        for mode in ("bm25", "dense")
    ]
    expected = rrf_fuse(rankings)
    for hit in retriever.search(query, 5):
        assert hit.score == pytest.approx(expected[order.index(hit.chunk_id)])


def test_bm25_works_without_an_embedder(corpus):
    offline = HybridRetriever(corpus)
    assert offline.search("đăng ký tạm trú", 1, "bm25")[0].chunk_id == "LCT2020_D27_K1"
    with pytest.raises(ValueError, match="needs an embedder"):
        offline.search("đăng ký tạm trú")


def test_a_query_without_known_words_returns_nothing(corpus):
    assert HybridRetriever(corpus).search("zzz qqq", mode="bm25") == []


def test_contract_search_keeps_the_best_hit_of_each_clause(retriever):
    clauses = ["Bên thuê không được đăng ký tạm trú", "Bên thuê mất toàn bộ tiền đặt cọc"]
    ids = [h.chunk_id for h in retriever.search_contract(clauses, 4)]
    assert len(ids) == len(set(ids)) == 4
    assert {"LCT2020_D27_K1", "BLDS2015_D328_K2"} <= set(ids)


# --- Gemini embeddings (fake SDK client) ---


class FakeEmbeddingClient:
    def __init__(self, merge=False):
        self.calls = []
        self.models = self
        self._merge = merge

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config))
        count = 1 if self._merge else len(contents)
        values = [[float(len(t))] + [1.0] * (EMBEDDING_DIM - 1) for t in contents[:count]]
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=v) for v in values]
        )


def make_embedder(tmp_path, client, **settings):
    return GeminiEmbedder(Settings(**settings), client, tmp_path / "cache.npz")


def test_embeddings_are_cached_on_disk_and_invalidated_by_content(tmp_path):
    client = FakeEmbeddingClient()
    first = make_embedder(tmp_path, client).embed(["a", "bb"], "RETRIEVAL_DOCUMENT", persist=True)
    config = client.calls[0][2]
    assert (config.output_dimensionality, config.task_type) == (768, "RETRIEVAL_DOCUMENT")

    reloaded = make_embedder(tmp_path, client)
    again = reloaded.embed(["a", "bb"], "RETRIEVAL_DOCUMENT", persist=True)
    assert len(client.calls) == 1
    np.testing.assert_array_equal(first, again)

    reloaded.embed(["a", "changed"], "RETRIEVAL_DOCUMENT", persist=True)
    assert client.calls[-1][1] == ["changed"]
    reloaded.embed(["a"], "RETRIEVAL_QUERY")
    assert client.calls[-1][1] == ["a"]  # the task is part of the key
    make_embedder(tmp_path, client, gemini_embedding_model="other").embed(["a"], "RETRIEVAL_QUERY")
    assert client.calls[-1][0] == "other"


def test_contract_text_is_not_persisted(tmp_path):
    embedder = make_embedder(tmp_path, FakeEmbeddingClient())
    embedder.embed(["điều khoản hợp đồng"], "RETRIEVAL_QUERY")
    assert not (tmp_path / "cache.npz").exists()


def test_damaged_cache_is_rebuilt(tmp_path):
    (tmp_path / "cache.npz").write_bytes(b"not a zip file")
    client = FakeEmbeddingClient()
    make_embedder(tmp_path, client).embed(["a"], "RETRIEVAL_DOCUMENT", persist=True)
    assert len(client.calls) == 1


def test_merged_embeddings_are_rejected(tmp_path):
    embedder = make_embedder(tmp_path, FakeEmbeddingClient(merge=True))
    with pytest.raises(LLMClientError, match="one 768-dimension vector per text"):
        embedder.embed(["a", "b"], "RETRIEVAL_DOCUMENT")
