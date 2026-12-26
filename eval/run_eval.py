"""Benchmark CLI: retrieval quality, and No-RAG vs RAG contract audits.

    python eval/run_eval.py --dry-run          # offline, simulated answers
    python eval/run_eval.py --retrieval-only   # real embeddings, no LLM calls
    python eval/run_eval.py --limit 3          # smoke test on three contracts
    python eval/run_eval.py                    # full benchmark, needs GEMINI_API_KEY

Only a complete real run (retrieval, all contracts, both modes, no API errors) writes
benchmark_report.json and docs/assets/. Everything else goes to eval/results/dry_run* or
eval/results/partial*.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # allows `python eval/run_eval.py`

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402
from rich import box  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from eval import metrics  # noqa: E402
from eval.visualize import generate_charts  # noqa: E402
from src.auditor import MODE_PROMPTS, LeaseAuditor  # noqa: E402
from src.citation_verifier import NONEXISTENT_ARTICLE, VERIFIED, WRONG_LAW_VERSION  # noqa: E402
from src.config import ConfigurationError, load_settings  # noqa: E402
from src.corpus import CorpusError, LegalChunk, load_corpus, parse_article_ref  # noqa: E402
from src.llm_client import (  # noqa: E402
    GeminiClient,
    LLMClient,
    LLMClientError,
    LLMResponseError,
    LLMResult,
)
from src.pii_redactor import redact_pii  # noqa: E402
from src.prompt_loader import PromptError  # noqa: E402
from src.retriever import GeminiEmbedder, HashingEmbedder, HybridRetriever  # noqa: E402
from src.schemas import AuditMode, ClauseCategory, LLMContractAuditResponse  # noqa: E402

CONTRACTS_PATH = PROJECT_ROOT / "eval" / "contracts_dataset.jsonl"
QUERIES_PATH = PROJECT_ROOT / "eval" / "retrieval_queries.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"
AUDIT_MODES: list[AuditMode] = ["no_rag", "rag"]
RETRIEVAL_VARIANTS = {"bm25_only": "bm25", "dense_only": "dense", "hybrid_rrf": "hybrid"}
RETRIEVAL_DEPTH = 10  # ranks considered for MRR
DEFAULT_DELAY_SECONDS = 4.5
MAX_CONSECUTIVE_API_ERRORS = 3
DRY_RUN_MODEL = "dry-run-mock"
NOT_A_RISK = ClauseCategory.VALID_STANDARD_CLAUSE.value

ModelT = TypeVar("ModelT", bound=BaseModel)


class ContractCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    text: str
    expected_has_risk: bool
    expected_categories: list[ClauseCategory]
    expected_chunk_ids: list[str]
    difficulty: str = Field(pattern="^(easy|medium|hard)$")


class RetrievalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    query: str
    expected_chunk_ids: list[str] = Field(min_length=1)


def _load_jsonl(path: Path, model: type[ModelT]) -> list[ModelT]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def load_contracts(path: Path = CONTRACTS_PATH) -> list[ContractCase]:
    return _load_jsonl(path, ContractCase)


def load_queries(path: Path = QUERIES_PATH) -> list[RetrievalQuery]:
    return _load_jsonl(path, RetrievalQuery)


class DryRunClient:
    """Offline client that perturbs the expected labels deterministically.

    Its scores are invented to exercise the pipeline and say nothing about either mode.
    """

    WRONG_REFERENCES = [
        "Khoản 1 Điều 132 Luật Nhà ở 2014",
        "Điều 999 Bộ luật Dân sự 2015",
        "Điều 131 Bộ luật Dân sự 2015",
    ]

    def __init__(self, cases: Sequence[ContractCase], corpus: Sequence[LegalChunk], mode: str):
        self._cases = {redact_pii(c.text)[0]: c for c in cases}
        self._refs = {c.chunk_id: c.article_ref for c in corpus}
        self._mode = mode

    def generate(self, system_instruction: str, user_text: str) -> LLMResult:
        case = next(c for text, c in self._cases.items() if text in user_text)
        digest = hashlib.sha256(f"{self._mode}:{case.id}".encode()).digest()
        noisy = digest[0] < (120 if self._mode == "no_rag" else 40)
        categories = [c.value for c in case.expected_categories]
        if noisy:
            categories = categories[1:] or ["HIDDEN_OR_UNFAIR_PENALTY"]
        given = re.findall(r"^\s*\[([A-Z0-9_]+)\] ", user_text, re.MULTILINE)
        gold = [i for i in case.expected_chunk_ids if self._mode == "no_rag" or i in given]
        citations = [
            {"chunk_id": i if self._mode == "rag" else None, "article_ref": self._refs[i]}
            for i in gold
        ]
        if noisy:
            wrong = self.WRONG_REFERENCES[digest[1] % len(self.WRONG_REFERENCES)]
            citations.append({"chunk_id": None, "article_ref": wrong})
        response = LLMContractAuditResponse.model_validate(
            {
                "has_unfair_clauses": bool(categories),
                "overall_risk": "HIGH_RISK" if categories else "FAIR",
                "risk_score": 75 if categories else 5,
                "summary": "Kết quả mô phỏng (dry run).",
                "findings": [
                    {
                        "category": category,
                        "severity": "medium",
                        "clause_quote": case.title,
                        "explanation": "Mô phỏng.",
                        "suggested_revision": "Mô phỏng.",
                        "citations": [c | {"relevance_note": "Mô phỏng."} for c in citations]
                        if position == 0
                        else [],
                    }
                    for position, category in enumerate(categories)
                ],
                "missing_protections": [],
            }
        )
        return LLMResult(
            response=response,
            model_name=DRY_RUN_MODEL,
            latency_ms=900.0 + digest[2] * 5,
            input_tokens=(len(system_instruction) + len(user_text)) // 4,
            output_tokens=250 + digest[3],
        )


# --- Retrieval benchmark ---


def run_retrieval_benchmark(
    retriever: HybridRetriever, queries: Sequence[RetrievalQuery]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, mode in RETRIEVAL_VARIANTS.items():
        own = []
        for query in queries:
            hits = retriever.search(query.query, RETRIEVAL_DEPTH, mode, persist_query=True)
            ranked, gold = [h.chunk_id for h in hits], query.expected_chunk_ids
            own.append(
                {
                    "variant": name,
                    **query.model_dump(),
                    "retrieved": ranked,
                    "recall_at_3": metrics.recall_at_k(ranked, gold, 3),
                    "recall_at_5": metrics.recall_at_k(ranked, gold, 5),
                    "reciprocal_rank": metrics.reciprocal_rank(ranked, gold),
                }
            )
        summary[name] = {
            "n_queries": len(own),
            "recall_at_3": metrics.mean([r["recall_at_3"] for r in own]),
            "recall_at_5": metrics.mean([r["recall_at_5"] for r in own]),
            "mrr": metrics.mean([r["reciprocal_rank"] for r in own]),
        }
        rows += own
    return summary, rows


# --- End-to-end benchmark ---


def evaluate_case(auditor: LeaseAuditor, case: ContractCase, mode: AuditMode) -> dict[str, Any]:
    row: dict[str, Any] = {
        "mode": mode,
        **case.model_dump(mode="json", exclude={"text"}),
        "status": "ok",
        "error": None,
        "prediction": None,
        "retrieved_chunk_ids": [],
    }
    try:
        result = auditor.audit(case.text)
    except LLMResponseError as exc:
        return row | {"status": "schema_invalid", "error": str(exc)}
    except LLMClientError as exc:
        return row | {"status": "api_error", "error": str(exc)}
    # Only what is scored, so new runs keep the format of the saved report.
    not_scored = {"retrieved_chunks", "disclaimer", "source_type", "redacted_text"}
    prediction = result.model_dump(mode="json", exclude=not_scored)
    return row | {
        "prediction": prediction,
        "retrieved_chunk_ids": [c.chunk_id for c in result.retrieved_chunks],
        "correct": result.has_unfair_clauses == case.expected_has_risk
        and predicted_categories(prediction) == set(row["expected_categories"]),
    }


def predicted_categories(prediction: dict[str, Any] | None) -> set[str]:
    findings = prediction["findings"] if prediction else []
    return {f["category"] for f in findings} - {NOT_A_RISK}


def run_audit_benchmark(
    auditors: dict[AuditMode, LeaseAuditor],
    cases: Sequence[ContractCase],
    delay: float,
    console: Console,
) -> list[dict[str, Any]]:
    """Run every contract in each mode; stop early if the API keeps failing."""
    rows: list[dict[str, Any]] = []
    total = len(auditors) * len(cases)
    consecutive_errors = 0
    for mode, auditor in auditors.items():
        for case in cases:
            if rows and delay:
                time.sleep(delay)
            row = evaluate_case(auditor, case, mode)
            rows.append(row)
            label = row["status"] if row["status"] != "ok" else ("ok" if row["correct"] else "miss")
            console.print(f"[{len(rows):>3}/{total}] {mode:<7} {case.id} {label}", markup=False)
            if row["error"]:
                console.print(f"          {row['error']}", markup=False)
            consecutive_errors = consecutive_errors + 1 if row["status"] == "api_error" else 0
            if consecutive_errors == MAX_CONSECUTIVE_API_ERRORS:
                console.print("Stopping: the API failed repeatedly (check the key and quota).")
                return rows
    return rows


def summarize(
    rows: Sequence[dict[str, Any]], mode: str, corpus: Sequence[LegalChunk]
) -> dict[str, Any]:
    """Metrics for one mode. API errors are not model answers, so they are not scored."""
    scored = [r for r in rows if r["status"] != "api_error"]
    predictions = [r["prediction"] for r in scored]
    valid = [p for p in predictions if p is not None]
    cm = metrics.confusion_matrix(
        [r["expected_has_risk"] for r in scored],
        [p and p["has_unfair_clauses"] for p in predictions],
    )
    categories = metrics.micro_prf(
        [r["expected_categories"] for r in scored], [predicted_categories(p) for p in predictions]
    )
    articles = {c.chunk_id: parse_article_ref(c.article_ref).article_key for c in corpus}
    checks = [
        [
            metrics.ScoredCitation(c["status"], c["article_key"])
            for c in (p["citation_verification_summary"]["checks"] if p else [])
        ]
        for p in predictions
    ]
    citations = metrics.citation_metrics(
        checks,
        [{articles[i] for i in r["expected_chunk_ids"]} for r in scored],
        VERIFIED,
        {WRONG_LAW_VERSION, NONEXISTENT_ARTICLE},
    )
    latencies = [p["latency_ms"] for p in valid]
    tokens = [
        p["input_tokens"] + p["output_tokens"]
        for p in valid
        if p["input_tokens"] is not None and p["output_tokens"] is not None
    ]
    fpr = metrics.false_positive_rate(cm)
    # How much of the gold law reached the model at all: the ceiling for its citations.
    context_recall = [
        metrics.recall_at_k(
            r["retrieved_chunk_ids"], r["expected_chunk_ids"], len(r["retrieved_chunk_ids"])
        )
        for r in scored
        if mode == "rag" and r["expected_chunk_ids"] and r["prediction"]
    ]
    return {
        "n_scored": len(scored),
        "n_api_errors": len(rows) - len(scored),
        "risk_accuracy": metrics.accuracy(cm),
        "fpr": fpr,
        "specificity": None if fpr is None else 1 - fpr,
        "category_precision": categories.precision,
        "category_recall": categories.recall,
        "category_f1": categories.f1,
        "n_citations": citations.total,
        "citation_grounding_rate": citations.grounding_rate,
        "citation_accuracy": citations.accuracy,
        "gold_article_recall": citations.gold_article_recall,
        "hallucinated_law_rate": citations.hallucinated_rate,
        "proven_wrong_law_rate": citations.proven_wrong_rate,
        "citation_status_counts": dict(Counter(c.status for own in checks for c in own)),
        "context_recall": metrics.mean(context_recall),
        "schema_validity_rate": metrics.ratio(len(valid), len(scored)),
        "mean_latency_ms": metrics.mean(latencies),
        "p95_latency_ms": metrics.p95(latencies),
        "avg_total_tokens": metrics.mean(tokens),
        "confusion_matrix": vars(cm),
        "served_models": sorted({p["model_name"] for p in valid}),
    }


# --- Output ---


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _decimal(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


RETRIEVAL_ROWS = [
    ("recall_at_3", "Recall@3", _percent),
    ("recall_at_5", "Recall@5", _percent),
    ("mrr", "MRR", _decimal),
    ("n_queries", "Queries", _number),
]
AUDIT_ROWS = [
    ("risk_accuracy", "Contract Risk Accuracy", _percent),
    ("fpr", "False Positive Rate (fair contracts)", _percent),
    ("category_precision", "Clause Category Precision", _percent),
    ("category_recall", "Clause Category Recall", _percent),
    ("category_f1", "Clause Category F1", _percent),
    ("citation_grounding_rate", "Citation Grounding Rate", _percent),
    ("citation_accuracy", "Citation Accuracy (gold article)", _percent),
    ("gold_article_recall", "Gold Law Article Recall", _percent),
    ("hallucinated_law_rate", "Hallucinated / Ungrounded Law Rate", _percent),
    ("proven_wrong_law_rate", "  of which wrong version / nonexistent", _percent),
    ("context_recall", "Gold Chunks in Retrieved Context", _percent),
    ("schema_validity_rate", "JSON Schema Validity", _percent),
    ("mean_latency_ms", "Mean Latency (ms)", _number),
    ("p95_latency_ms", "P95 Latency (ms)", _number),
    ("avg_total_tokens", "Avg Total Tokens", _number),
    ("n_citations", "Citations emitted", _number),
    ("n_scored", "Contracts scored", _number),
    ("n_api_errors", "API errors", _number),
]


def build_table(summary: dict[str, Any], rows: list[tuple[str, str, Any]], title: str) -> Table:
    # ASCII borders render in every Windows terminal and code page.
    table = Table(title=title, box=box.ASCII)
    table.add_column("Metric")
    for name in summary:
        table.add_column(name, justify="right")
    for key, label, fmt in rows:
        table.add_row(label, *(fmt(values[key]) for values in summary.values()))
    return table


def output_paths(dry_run: bool, complete: bool) -> tuple[Path, Path]:
    """Return (report path, charts directory). Real artifacts need a complete real run."""
    if dry_run:
        return RESULTS_DIR / "dry_run_report.json", RESULTS_DIR / "dry_run"
    if complete:
        return RESULTS_DIR / "benchmark_report.json", ASSETS_DIR
    return RESULTS_DIR / "partial_report.json", RESULTS_DIR / "partial"


def _fingerprint(items: Sequence[BaseModel]) -> str:
    # Hashes parsed content, so Git line-ending conversion does not change it.
    return hashlib.sha256("\n".join(i.model_dump_json() for i in items).encode()).hexdigest()


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def non_negative_float(value: str) -> float:
    number = float(value)
    if not 0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("must be zero or more")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark retrieval and No-RAG vs RAG audits.")
    parser.add_argument("--modes", nargs="+", choices=AUDIT_MODES, default=AUDIT_MODES)
    parser.add_argument("--limit", type=positive_int, help="only audit the first N contracts")
    parser.add_argument(
        "--delay", type=non_negative_float, default=DEFAULT_DELAY_SECONDS,
        help="seconds between LLM calls (default: %(default)s; always 0 with --dry-run)",
    )  # fmt: skip
    parser.add_argument(
        "--retrieval-only", action="store_true", help="skip the audits, make no LLM calls"
    )
    parser.add_argument("--dry-run", action="store_true", help="simulate everything offline")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    console = Console()

    modes: list[AuditMode] = [] if args.retrieval_only else list(dict.fromkeys(args.modes))
    all_cases, queries = load_contracts(), load_queries()
    cases = all_cases[: args.limit]
    delay = 0.0 if args.dry_run else args.delay
    try:
        corpus = load_corpus()
        settings = load_settings()
        clients: dict[AuditMode, LLMClient]
        if args.dry_run:
            model, embedding_model, temperature = DRY_RUN_MODEL, "hashing-trigrams", None
            retriever = HybridRetriever(corpus, HashingEmbedder())
            clients = {m: DryRunClient(cases, corpus, m) for m in modes}
        else:
            model, embedding_model = settings.gemini_model, settings.gemini_embedding_model
            temperature = settings.temperature
            retriever = HybridRetriever(corpus, GeminiEmbedder(settings))
            clients = dict.fromkeys(modes, GeminiClient(settings))
        auditors = {
            m: LeaseAuditor(client, corpus, m, retriever, settings.top_k)
            for m, client in clients.items()
        }
        retrieval_summary, retrieval_rows = run_retrieval_benchmark(retriever, queries)
    except (ConfigurationError, CorpusError, PromptError, LLMClientError) as exc:
        console.print(f"Error: {exc}", markup=False)
        return 2

    suffix = " (DRY RUN, simulated)" if args.dry_run else ""
    console.print(build_table(retrieval_summary, RETRIEVAL_ROWS, "Retrieval benchmark" + suffix))

    rows = run_audit_benchmark(auditors, cases, delay, console)
    audit_summary = {
        m: summarize(own, m, corpus) for m in modes if (own := [r for r in rows if r["mode"] == m])
    }
    has_api_errors = any(r["status"] == "api_error" for r in rows)
    complete = (
        len(cases) == len(all_cases) and set(modes) == set(AUDIT_MODES) and not has_api_errors
    )
    report = {
        "metadata": {
            "dry_run": args.dry_run,
            "complete": complete,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "configured_model": model,
            "embedding_model": embedding_model,
            "temperature": temperature,
            "top_k": settings.top_k,
            "delay_seconds": delay,
            "n_contracts": len(cases) if modes else 0,
            "prompts": {m: MODE_PROMPTS[m] for m in modes},
            "contracts_sha256": _fingerprint(all_cases),
            "queries_sha256": _fingerprint(queries),
            "corpus_sha256": _fingerprint(corpus),
        },
        "retrieval_summary": retrieval_summary,
        "audit_summary": audit_summary,
        "retrieval_results": retrieval_rows,
        "audit_results": rows,
    }
    report_path, charts_dir = output_paths(args.dry_run, complete)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    if audit_summary:
        console.print(build_table(audit_summary, AUDIT_ROWS, "No-RAG vs RAG" + suffix))
    console.print(f"Report: {report_path}", markup=False, soft_wrap=True)
    for chart in generate_charts(report, charts_dir):
        console.print(f"Chart:  {chart}", markup=False, soft_wrap=True)
    if has_api_errors:
        console.print("API errors occurred, so benchmark_report.json was not updated.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
