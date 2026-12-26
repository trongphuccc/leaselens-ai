"""Pydantic models for the LLM's structured output and the final audit result."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr
from pydantic.json_schema import SkipJsonSchema

AuditMode = Literal["no_rag", "rag"]
RiskSeverity = Literal["low", "medium", "high"]
SourceType = Literal["text", "pdf", "image"]

DISCLAIMER = (
    "Kết quả chỉ mang tính tham khảo và giáo dục, không phải tư vấn pháp lý. "
    "Hãy đối chiếu văn bản chính thức hoặc hỏi luật sư trước khi ký."
)


class OverallRisk(str, Enum):
    FAIR = "FAIR"
    CAUTION = "CAUTION"
    HIGH_RISK = "HIGH_RISK"


class ClauseCategory(str, Enum):
    UNFAIR_DEPOSIT_FORFEITURE = "UNFAIR_DEPOSIT_FORFEITURE"
    ARBITRARY_LANDLORD_TERMINATION = "ARBITRARY_LANDLORD_TERMINATION"
    NO_NOTICE_RENT_INCREASE = "NO_NOTICE_RENT_INCREASE"
    NORMAL_WEAR_DEDUCTION = "NORMAL_WEAR_DEDUCTION"
    EXCESSIVE_UTILITY_MARKUP = "EXCESSIVE_UTILITY_MARKUP"
    LANDLORD_UNANNOUNCED_ENTRY = "LANDLORD_UNANNOUNCED_ENTRY"
    RESIDENCE_REGISTRATION_BAN = "RESIDENCE_REGISTRATION_BAN"
    HIDDEN_OR_UNFAIR_PENALTY = "HIDDEN_OR_UNFAIR_PENALTY"
    VALID_STANDARD_CLAUSE = "VALID_STANDARD_CLAUSE"


class LegalCitation(BaseModel):
    chunk_id: Optional[str] = None
    article_ref: str
    relevance_note: str
    # Hidden from the schema sent to the LLM and always overwritten by citation_verifier.
    verified: SkipJsonSchema[bool] = False


class RiskyClause(BaseModel):
    category: ClauseCategory
    severity: RiskSeverity
    clause_quote: str
    explanation: str
    suggested_revision: str
    citations: list[LegalCitation]


# Passed to Gemini as `response_schema`; the SDK sends the docstring along as its description.
class LLMContractAuditResponse(BaseModel):
    """Audit of a Vietnamese residential lease from the tenant's point of view."""

    has_unfair_clauses: bool
    overall_risk: OverallRisk
    risk_score: int = Field(ge=0, le=100)
    summary: str
    findings: list[RiskyClause]
    missing_protections: list[str]


class RetrievedChunk(BaseModel):
    chunk_id: str
    article_ref: str
    text: str
    score: float


class CitationCheck(BaseModel):
    """Outcome for one emitted citation. `status` is "verified" or the reason it failed."""

    chunk_id: Optional[str]
    article_ref: str
    status: str
    # Law and article number, e.g. "luật nhà ở 2023|172"; None when the reference is unreadable.
    article_key: Optional[str] = None


class CitationVerificationSummary(BaseModel):
    total: int
    verified: int
    checks: list[CitationCheck]


class PiiRedactionReport(BaseModel):
    """How many values of each PII type were masked. Never prints or serializes the raw values."""

    counts: dict[str, int] = {}
    # Placeholder -> original value. Private attributes stay out of repr() and model_dump().
    _originals: dict[str, str] = PrivateAttr(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class ContractAuditResult(LLMContractAuditResponse):
    """LLM output plus verification results and runtime telemetry."""

    source_type: SourceType = "text"
    # What the model saw: PII is already replaced by placeholders.
    redacted_text: str

    mode: AuditMode
    prompt_version: str
    model_name: str
    latency_ms: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    pii_redacted_counts: dict[str, int]
    retrieved_chunks: list[RetrievedChunk]
    citation_verification_summary: CitationVerificationSummary
    disclaimer: str = DISCLAIMER
