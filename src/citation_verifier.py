"""Checks every LLM citation against the retrieved excerpts or the corpus.

- rag: the cited chunk_id must be one of the retrieved excerpts, and article_ref must name that
  excerpt's article and clause. A more specific reference (adding a point) is accepted.
- no_rag: article_ref must name an article that exists in the corpus. The clause is not checked,
  because the model never saw how the corpus is split. This is lenient towards the baseline.

The corpus covers only part of each law, so NOT_IN_CORPUS means "could not be confirmed". Only
WRONG_LAW_VERSION and NONEXISTENT_ARTICLE prove that a citation is wrong.
"""

from collections.abc import Sequence

from src.corpus import ArticleRef, LegalChunk, parse_article_ref
from src.schemas import (
    AuditMode,
    CitationCheck,
    CitationVerificationSummary,
    LegalCitation,
    RiskyClause,
)

VERIFIED = "verified"
UNREADABLE = "unreadable_reference"
WRONG_LAW_VERSION = "wrong_law_version"
NONEXISTENT_ARTICLE = "nonexistent_article"
NOT_IN_CORPUS = "not_in_corpus"
CHUNK_NOT_RETRIEVED = "chunk_not_retrieved"
REF_MISMATCH = "article_ref_mismatch"

# Number of the last article in each law.
_LAST_ARTICLE = {
    "luật nhà ở 2023": 198,
    "bộ luật dân sự 2015": 689,
    "luật cư trú 2020": 38,
    "hiến pháp 2013": 120,
    "thông tư 60/2025/tt-bct": 21,
}


def _rejection_reason(ref: ArticleRef, corpus_laws: set[str]) -> str | None:
    if ref.law is None or ref.article is None:
        return UNREADABLE
    if ref.law not in corpus_laws:
        title = ref.law.rsplit(" ", 1)[0]
        same_law = ref.law.endswith("/tt-bct") if title == "thông tư" else any(
            law.rsplit(" ", 1)[0] == title for law in corpus_laws
        )  # fmt: skip
        return WRONG_LAW_VERSION if same_law else NOT_IN_CORPUS
    if not 1 <= int(ref.article) <= _LAST_ARTICLE.get(ref.law, int(ref.article)):
        return NONEXISTENT_ARTICLE
    return None


def _matches_chunk(cited: ArticleRef, chunk: ArticleRef) -> bool:
    """True when the citation repeats every part (law, article, clause, point) of the chunk."""
    return all(
        expected is None or getattr(cited, part) == expected
        for part, expected in vars(chunk).items()
    )


def check_citation(
    citation: LegalCitation,
    mode: AuditMode,
    corpus: Sequence[LegalChunk],
    retrieved_ids: Sequence[str] = (),
) -> CitationCheck:
    ref = parse_article_ref(citation.article_ref)
    corpus_refs = {c.chunk_id: parse_article_ref(c.article_ref) for c in corpus}
    status = _rejection_reason(ref, {r.law for r in corpus_refs.values() if r.law})
    if status is None:
        if mode == "no_rag":
            known = {r.article_key for r in corpus_refs.values()}
            status = VERIFIED if ref.article_key in known else NOT_IN_CORPUS
        elif citation.chunk_id not in retrieved_ids or citation.chunk_id not in corpus_refs:
            status = CHUNK_NOT_RETRIEVED
        elif not _matches_chunk(ref, corpus_refs[citation.chunk_id]):
            status = REF_MISMATCH
        else:
            status = VERIFIED
    return CitationCheck(
        chunk_id=citation.chunk_id,
        article_ref=citation.article_ref,
        status=status,
        article_key=ref.article_key,
    )


def verify_findings(
    findings: Sequence[RiskyClause],
    mode: AuditMode,
    corpus: Sequence[LegalChunk],
    retrieved_ids: Sequence[str] = (),
) -> tuple[list[RiskyClause], CitationVerificationSummary]:
    """Return copies of the findings with `verified` set by this module, plus a summary."""
    checked_findings: list[RiskyClause] = []
    checks: list[CitationCheck] = []
    for finding in findings:
        citations = []
        for citation in finding.citations:
            if mode == "no_rag":  # the baseline sees no excerpts, so any id is made up
                citation = citation.model_copy(update={"chunk_id": None})
            check = check_citation(citation, mode, corpus, retrieved_ids)
            checks.append(check)
            citations.append(citation.model_copy(update={"verified": check.status == VERIFIED}))
        checked_findings.append(finding.model_copy(update={"citations": citations}))
    return checked_findings, CitationVerificationSummary(
        total=len(checks), verified=sum(c.status == VERIFIED for c in checks), checks=checks
    )
