"""Core orchestrator: redacts PII, retrieves law excerpts, calls the LLM and verifies citations."""

import re
from collections.abc import Sequence

from src.citation_verifier import verify_findings
from src.corpus import LegalChunk
from src.document_loader import (
    MIN_TEXT_CHARS,
    InputValidationError,
    detect_file_type,
    extract_pdf_text,
    image_mime_type,
    normalize_text,
)
from src.llm_client import LLMClient
from src.pii_redactor import redact_pii
from src.prompt_loader import load_prompt
from src.retriever import HybridRetriever, RetrievalMode
from src.schemas import AuditMode, ContractAuditResult, RetrievedChunk

MAX_CONTRACT_CHARS = 30_000
MIN_CLAUSE_CHARS = 25
MODE_PROMPTS: dict[AuditMode, str] = {"no_rag": "baseline_no_rag", "rag": "rag_grounded"}


# "Điều 3." or "Mục 3:" anywhere after a sentence, and "3." or "3)" at the start of a line.
_CLAUSE_START = re.compile(
    r"(?:^|(?<=[.;])\s)[ \t]*(?=(?:Điều|Mục)[ \t]+\d+[.:])|^[ \t]*(?=\d{1,2}[.)]\s)",
    re.MULTILINE | re.IGNORECASE,
)


def split_clauses(contract: str) -> list[str]:
    """Split into numbered clauses, or into lines when the contract has no numbering.

    The text before the first clause (title and parties) says nothing about the law, so it is left
    out of the search queries. The LLM still receives the whole contract.
    """
    numbered = [p.strip() for p in _CLAUSE_START.split(contract)[1:] if p.strip()]
    lines = [p.strip() for p in contract.splitlines() if len(p.strip()) >= MIN_CLAUSE_CHARS]
    return numbered or lines or [contract.strip()]


def format_legal_context(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}] {c.article_ref}\n{c.text}" for c in chunks)


class LeaseAuditor:
    """Audits contracts in one mode.

    "no_rag" is the ablation baseline: the same model without law excerpts. "rag" adds hybrid
    retrieval. Both modes redact PII first and have their citations checked afterwards.
    """

    def __init__(
        self,
        client: LLMClient,
        corpus: Sequence[LegalChunk],
        mode: AuditMode = "rag",
        retriever: HybridRetriever | None = None,
        top_k: int = 12,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> None:
        if mode not in MODE_PROMPTS:
            raise ValueError(f"Unknown audit mode: {mode!r}")
        if mode == "rag" and retriever is None:
            raise ValueError("RAG mode needs a retriever.")
        self._client = client
        self._corpus = corpus
        self._mode = mode
        self._retriever = retriever
        self._top_k = top_k
        self._retrieval_mode = retrieval_mode
        self._prompt = load_prompt(MODE_PROMPTS[mode])
        self._system_instruction = self._prompt.render_system()

    def audit(self, contract_text: str) -> ContractAuditResult:
        if not isinstance(contract_text, str) or not contract_text.strip():
            raise InputValidationError("Contract text is empty.")
        if len(contract_text) > MAX_CONTRACT_CHARS:
            raise InputValidationError(f"Contract exceeds {MAX_CONTRACT_CHARS} characters.")
        # Everything below, including the embedding request, only sees the redacted text.
        redacted, pii_report = redact_pii(contract_text.strip())

        retrieved: list[RetrievedChunk] = []
        if self._mode == "rag" and self._retriever is not None:
            retrieved = self._retriever.search_contract(
                split_clauses(redacted), self._top_k, self._retrieval_mode
            )
        user_text = self._prompt.render_user(redacted, format_legal_context(retrieved))
        result = self._client.generate(self._system_instruction, user_text)

        findings, summary = verify_findings(
            result.response.findings, self._mode, self._corpus, [c.chunk_id for c in retrieved]
        )
        return ContractAuditResult(
            **result.response.model_dump(exclude={"findings"}),
            findings=findings,
            mode=self._mode,
            prompt_version=self._prompt.version,
            model_name=result.model_name,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            pii_redacted_counts=pii_report.counts,
            redacted_text=redacted,
            retrieved_chunks=retrieved,
            citation_verification_summary=summary,
        )

    def audit_image(self, image_bytes: bytes, mode: AuditMode | None = None) -> ContractAuditResult:
        """Transcribe a photo with Gemini Vision, then audit the transcript like any other text.

        The photo itself reaches the API unmasked. Redaction starts with the transcript.
        `mode` overrides the mode of this auditor.
        """
        if mode not in (None, self._mode):
            other = LeaseAuditor(
                self._client, self._corpus, mode, self._retriever, self._top_k, self._retrieval_mode
            )
            return other.audit_image(image_bytes)

        transcript = self._client.transcribe(image_bytes, image_mime_type(image_bytes))
        text = normalize_text(transcript.text)
        if len(text) < MIN_TEXT_CHARS:
            raise InputValidationError(
                "No contract text could be read from this photo. "
                "Take a sharper picture of the whole page and try again."
            )
        result = self.audit(text)
        # Telemetry covers both model calls.
        return result.model_copy(
            update={
                "source_type": "image",
                "latency_ms": result.latency_ms + transcript.latency_ms,
                "input_tokens": _add(result.input_tokens, transcript.input_tokens),
                "output_tokens": _add(result.output_tokens, transcript.output_tokens),
            }
        )

    def audit_file(self, data: bytes) -> ContractAuditResult:
        """Audit a PDF or a photo, whichever the content turns out to be."""
        if detect_file_type(data) == "image":
            return self.audit_image(data)
        return self.audit(extract_pdf_text(data)).model_copy(update={"source_type": "pdf"})


def _add(first: int | None, second: int | None) -> int | None:
    return None if first is None or second is None else first + second
