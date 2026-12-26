"""FastAPI backend: JSON API plus the static single-page UI.

uvicorn app.main:app
"""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.samples import FILE_SAMPLES, TEXT_SAMPLES
from src import __version__
from src.auditor import LeaseAuditor
from src.config import PROJECT_ROOT, ConfigurationError, load_settings
from src.corpus import LegalChunk, load_corpus, parse_article_ref
from src.document_loader import MAX_FILE_BYTES, FileTooLargeError, InputValidationError
from src.llm_client import (
    GeminiClient,
    LLMClient,
    LLMClientError,
    LLMResponseError,
    LLMUnavailableError,
)
from src.retriever import CACHE_PATH, GeminiEmbedder, HybridRetriever
from src.schemas import AuditMode, ContractAuditResult

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORT_PATH = PROJECT_ROOT / "eval" / "results" / "benchmark_report.json"

app = FastAPI(title="LeaseLens AI", version=__version__)


# --- Errors: every failure is {"detail": "<message for the user>"} ---


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status_code)


@app.exception_handler(RequestValidationError)
def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0]
    return _error(400, f"Invalid request: {first['loc'][-1]}: {first['msg']}.")


@app.exception_handler(InputValidationError)
def _bad_input(_: Request, exc: InputValidationError) -> JSONResponse:
    return _error(413 if isinstance(exc, FileTooLargeError) else 400, str(exc))


@app.exception_handler(ConfigurationError)
def _not_configured(_: Request, exc: ConfigurationError) -> JSONResponse:
    return _error(503, str(exc))


@app.exception_handler(LLMClientError)
def _llm_failed(_: Request, exc: LLMClientError) -> JSONResponse:
    logger.error("%s", exc)
    if isinstance(exc, LLMUnavailableError):
        return _error(503, "Gemini is busy or out of quota. Wait a minute, then audit again.")
    if isinstance(exc, LLMResponseError):
        return _error(502, "Gemini did not return a usable audit. Audit the contract again.")
    return _error(502, "Gemini rejected the request. Check the API key and model on the server.")


# --- Services, created on first use so the read-only pages work without a key ---


@lru_cache
def get_corpus() -> list[LegalChunk]:
    return load_corpus()


@lru_cache
def get_llm_client() -> LLMClient:
    return GeminiClient(load_settings())


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever(get_corpus(), GeminiEmbedder(load_settings()))


def create_auditor(mode: AuditMode) -> LeaseAuditor:
    retriever = get_retriever() if mode == "rag" else None
    return LeaseAuditor(get_llm_client(), get_corpus(), mode, retriever, load_settings().top_k)


# --- API ---


class TextRequest(BaseModel):
    text: str
    mode: AuditMode = "rag"


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = load_settings()
    return {
        "status": "ok",
        "version": __version__,
        "model": settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
        "corpus_chunks": len(get_corpus()),
        "api_key_configured": bool(settings.gemini_api_key.get_secret_value().strip()),
        # False means the first RAG audit embeds the corpus before it answers.
        "embedding_cache_loaded": CACHE_PATH.is_file(),
    }


# Plain `def` endpoints: the Gemini client blocks, so FastAPI runs them in its thread pool.
@app.post("/api/audit/text")
def audit_text(body: TextRequest) -> ContractAuditResult:
    return create_auditor(body.mode).audit(body.text)


@app.post("/api/audit/file")
def audit_file(
    file: Annotated[UploadFile, File()], mode: Annotated[AuditMode, Form()] = "rag"
) -> ContractAuditResult:
    # One byte over the limit is enough to reject the file. Behind a public address, also cap the
    # request body at the reverse proxy: the upload is already in a temporary file here.
    data = file.file.read(MAX_FILE_BYTES + 1)
    return create_auditor(mode).audit_file(data)


@app.get("/api/corpus")
def corpus() -> list[dict[str, Any]]:
    """Every law excerpt. `article_key` links citations that carry no chunk_id (no_rag mode)."""
    return [
        chunk.model_dump() | {"article_key": parse_article_ref(chunk.article_ref).article_key}
        for chunk in get_corpus()
    ]


@app.get("/api/benchmark")
def benchmark() -> dict[str, Any]:
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return {
            **{key: report[key] for key in ("metadata", "retrieval_summary", "audit_summary")},
            "citation_errors": citation_errors(report["audit_results"]),
            "uncited_findings": uncited_findings(report["audit_results"]),
        }
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Cannot read %s: %s", REPORT_PATH, exc)
        raise HTTPException(503, "The benchmark report is missing or unreadable.") from exc


def _findings(rows: list[dict[str, Any]], mode: AuditMode) -> list[tuple[str, dict[str, Any]]]:
    return [
        (row["id"], finding)
        for row in rows
        if row["mode"] == mode and row["prediction"]
        for finding in row["prediction"]["findings"]
    ]


def citation_errors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unconfirmed No-RAG citations, next to what RAG cited for the same clause category."""
    grounded: dict[tuple[str, str], list[str]] = {}
    for contract_id, finding in _findings(rows, "rag"):
        refs = [c["article_ref"] for c in finding["citations"] if c["verified"]]
        grounded.setdefault((contract_id, finding["category"]), []).extend(refs)

    # The checks list every citation of a contract in the order of its findings.
    checks = {
        row["id"]: iter(row["prediction"]["citation_verification_summary"]["checks"])
        for row in rows
        if row["mode"] == "no_rag" and row["prediction"]
    }
    errors = []
    for contract_id, finding in _findings(rows, "no_rag"):
        for _ in finding["citations"]:
            check = next(checks[contract_id])
            if check["status"] != "verified":
                key = contract_id, finding["category"]
                errors.append(
                    {
                        "contract_id": contract_id,
                        "category": finding["category"],
                        "no_rag_ref": check["article_ref"],
                        "article_key": check["article_key"],
                        "status": check["status"],
                        "rag_refs": list(dict.fromkeys(grounded.get(key, []))),
                    }
                )
    return errors


def uncited_findings(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """RAG findings that were reported without a citation because no excerpt supported them."""
    return [
        {"contract_id": contract_id, "category": finding["category"]}
        for contract_id, finding in _findings(rows, "rag")
        if not finding["citations"]
    ]


@app.get("/api/samples")
def samples() -> dict[str, list[dict[str, str]]]:
    return {"texts": TEXT_SAMPLES, "files": FILE_SAMPLES}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/samples", StaticFiles(directory=PROJECT_ROOT / "docs" / "samples"), name="samples")
app.mount("/assets", StaticFiles(directory=PROJECT_ROOT / "docs" / "assets"), name="assets")
