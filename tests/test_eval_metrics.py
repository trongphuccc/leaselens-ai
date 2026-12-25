import json

import pytest

from eval import metrics, run_eval, visualize
from eval.metrics import ConfusionMatrix, ScoredCitation
from src.llm_client import LLMClientError, LLMResponseError

# --- Metrics ---


def test_retrieval_metrics():
    ranked = ["a", "b", "c", "d"]
    assert metrics.recall_at_k(ranked, ["b", "d"], 3) == 0.5
    assert metrics.recall_at_k(ranked, ["b", "d"], 5) == 1.0
    assert metrics.reciprocal_rank(ranked, ["d", "b"]) == 0.5
    assert metrics.reciprocal_rank(ranked, ["z"]) == 0.0
    with pytest.raises(ValueError):
        metrics.recall_at_k(ranked, [], 3)


def test_invalid_predictions_count_as_wrong():
    cm = metrics.confusion_matrix([True, True, False, False], [True, None, None, False])
    assert cm == ConfusionMatrix(tp=1, fp=1, tn=1, fn=1)
    assert metrics.accuracy(cm) == 0.5
    assert metrics.false_positive_rate(cm) == 0.5
    assert metrics.false_positive_rate(ConfusionMatrix(tp=3, fp=0, tn=0, fn=0)) is None


def test_micro_prf():
    result = metrics.micro_prf([{"A", "B"}, set(), {"C"}], [["A", "A"], ["D"], ["C"]])
    assert (result.precision, result.recall, result.f1) == pytest.approx((2 / 3, 2 / 3, 2 / 3))
    assert metrics.micro_prf([set()], [set()]).f1 is None


def test_citation_metrics():
    citations = [
        [ScoredCitation("ok", "law|1"), ScoredCitation("ok", "law|9"), ScoredCitation("old", "x")],
        [ScoredCitation("unknown", "law|2")],
        [],
    ]
    result = metrics.citation_metrics(citations, [{"law|1"}, {"law|2"}, set()], "ok", {"old"})
    assert result.total == 4
    assert result.grounding_rate == 0.5
    assert result.accuracy == 0.25
    assert result.gold_article_recall == 0.5  # an unconfirmed citation does not count
    assert result.hallucinated_rate == 0.5
    assert result.proven_wrong_rate == 0.25
    empty = metrics.citation_metrics([[]], [{"law|1"}], "ok", {"old"})
    assert (empty.grounding_rate, empty.hallucinated_rate) == (None, None)
    assert empty.gold_article_recall == 0.0


def test_latency_statistics():
    assert metrics.mean([]) is None and metrics.p95([]) is None
    assert metrics.p95([7.0]) == 7.0
    assert metrics.p95([float(n) for n in range(1, 101)]) == pytest.approx(95.05)


# --- Benchmark CLI ---


@pytest.fixture
def paths(tmp_path, monkeypatch):
    results, assets = tmp_path / "results", tmp_path / "assets"
    monkeypatch.setattr(run_eval, "RESULTS_DIR", results)
    monkeypatch.setattr(run_eval, "ASSETS_DIR", assets)
    return results, assets


def fake_live_run(monkeypatch, fail_with=None):
    """Replace the Gemini classes with offline ones, so a "real" run needs no network."""

    class Client:
        def __init__(self, settings):
            corpus = run_eval.load_corpus()
            self._mock = run_eval.DryRunClient(run_eval.load_contracts(), corpus, "no_rag")
            self._calls = 0

        def generate(self, system_instruction, user_text):
            self._calls += 1
            if fail_with and self._calls == 2:
                raise fail_with
            return self._mock.generate(system_instruction, user_text)

    monkeypatch.setattr(run_eval, "GeminiClient", Client)
    monkeypatch.setattr(run_eval, "GeminiEmbedder", lambda settings: run_eval.HashingEmbedder())


def test_dry_run_writes_only_dry_run_files(paths):
    results, assets = paths
    assert run_eval.main(["--dry-run"]) == 0
    report = json.loads((results / "dry_run_report.json").read_text("utf-8"))
    assert len(report["audit_results"]) == 60
    assert set(report["retrieval_summary"]) == {"bm25_only", "dense_only", "hybrid_rrf"}
    rag = report["audit_summary"]["rag"]
    assert rag["n_scored"] == 30 and rag["schema_validity_rate"] == 1.0
    assert rag["citation_grounding_rate"] + rag["hallucinated_law_rate"] == pytest.approx(1)
    assert {p.name for p in (results / "dry_run").iterdir()} == {
        "eval_rag_vs_norag.png", "eval_retrieval_comparison.png",
    }  # fmt: skip
    assert not (results / "benchmark_report.json").exists()
    assert not assets.exists()


def test_complete_live_run_writes_the_benchmark(paths, monkeypatch):
    fake_live_run(monkeypatch)
    assert run_eval.main(["--delay", "0"]) == 0
    assert (paths[0] / "benchmark_report.json").exists()
    assert len(list(paths[1].glob("*.png"))) == 2


@pytest.mark.parametrize("extra", [["--limit", "3"], ["--modes", "rag"], ["--retrieval-only"]])
def test_partial_live_runs_never_touch_the_benchmark(paths, monkeypatch, extra):
    fake_live_run(monkeypatch)
    assert run_eval.main(["--delay", "0", *extra]) == 0
    assert (paths[0] / "partial_report.json").exists()
    assert not (paths[0] / "benchmark_report.json").exists()
    assert not paths[1].exists()


def test_api_errors_block_the_benchmark(paths, monkeypatch):
    fake_live_run(monkeypatch, LLMClientError("quota"))
    assert run_eval.main(["--delay", "0"]) == 1
    report = json.loads((paths[0] / "partial_report.json").read_text("utf-8"))
    assert report["audit_summary"]["no_rag"]["n_api_errors"] == 1
    assert not (paths[0] / "benchmark_report.json").exists()


def test_schema_errors_are_scored(paths, monkeypatch):
    fake_live_run(monkeypatch, LLMResponseError("bad json"))
    assert run_eval.main(["--delay", "0"]) == 0
    report = json.loads((paths[0] / "benchmark_report.json").read_text("utf-8"))
    summary = report["audit_summary"]["no_rag"]
    assert summary["n_scored"] == 30
    assert summary["schema_validity_rate"] == pytest.approx(29 / 30)


def test_live_run_without_a_key_stops_early(paths):
    assert run_eval.main([]) == 2
    assert not paths[0].exists()


def test_charts_can_be_redrawn_without_touching_real_assets(tmp_path):
    report_path = tmp_path / "r.json"

    def target(**metadata):
        return visualize.default_output_dir({"metadata": metadata}, report_path)

    assert target(complete=True, dry_run=False) == visualize.ASSETS_DIR
    assert target(complete=True, dry_run=True) == tmp_path / "dry_run"
    assert target(complete=False, dry_run=False) == tmp_path / "partial"
