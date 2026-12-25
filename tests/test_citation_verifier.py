import pytest

from src.citation_verifier import (
    CHUNK_NOT_RETRIEVED,
    NONEXISTENT_ARTICLE,
    NOT_IN_CORPUS,
    REF_MISMATCH,
    UNREADABLE,
    VERIFIED,
    WRONG_LAW_VERSION,
    check_citation,
    verify_findings,
)
from src.corpus import ArticleRef, load_corpus, parse_article_ref
from src.schemas import LegalCitation, RiskyClause

CORPUS = load_corpus()
RETRIEVED = ["LNO2023_D172_K2", "BLDS2015_D418", "TT60_2025_D12_K5C"]


def cite(article_ref, chunk_id=None, verified=False):
    return LegalCitation(
        chunk_id=chunk_id, article_ref=article_ref, relevance_note="", verified=verified
    )


@pytest.mark.parametrize(
    "reference",
    [
        "Khoản 2 Điều 172 Luật Nhà ở 2023",
        "khoản 2, điều 172, luật nhà ở năm 2023",
        "Điều 172 khoản 2 Luật Nhà ở số 27/2023/QH15",
        "Điều 172.2  Luật  Nhà ở 2023 (27/2023/QH15)",
    ],
)
def test_reference_variants_parse_alike(reference):
    assert parse_article_ref(reference) == ArticleRef("luật nhà ở 2023", "172", "2")


def test_unreadable_references():
    assert parse_article_ref("Điều 328 Bộ luật Dân sự").law is None  # version unknown
    assert parse_article_ref("Điều 328 và Điều 418 Bộ luật Dân sự 2015").article is None
    assert parse_article_ref("Luật Nhà ở 2023").article is None


@pytest.mark.parametrize(
    ("chunk_id", "reference", "status"),
    [
        ("LNO2023_D172_K2", "Khoản 2 Điều 172 Luật Nhà ở 2023", VERIFIED),
        ("LNO2023_D172_K2", "Điểm b Khoản 2 Điều 172 Luật Nhà ở năm 2023", VERIFIED),
        ("BLDS2015_D418", "Khoản 2 Điều 418 Bộ luật Dân sự 2015", VERIFIED),
        ("LNO2023_D172_K2", "Khoản 4 Điều 172 Luật Nhà ở 2023", REF_MISMATCH),
        ("LNO2023_D172_K2", "Điều 172 Luật Nhà ở 2023", REF_MISMATCH),
        ("TT60_2025_D12_K5C", "Khoản 5 Điều 12 Thông tư 60/2025/TT-BCT", REF_MISMATCH),
        ("BLDS2015_D328_K2", "Khoản 2 Điều 328 Bộ luật Dân sự 2015", CHUNK_NOT_RETRIEVED),
        ("MADE_UP", "Khoản 2 Điều 172 Luật Nhà ở 2023", CHUNK_NOT_RETRIEVED),
        (None, "Khoản 2 Điều 172 Luật Nhà ở 2023", CHUNK_NOT_RETRIEVED),
        ("LNO2023_D172_K2", "Khoản 2 Điều 172 Luật Nhà ở 2014", WRONG_LAW_VERSION),
    ],
)
def test_rag_citations(chunk_id, reference, status):
    assert check_citation(cite(reference, chunk_id), "rag", CORPUS, RETRIEVED).status == status


@pytest.mark.parametrize(
    ("reference", "status"),
    [
        ("Khoản 2 Điều 328 Bộ luật Dân sự 2015", VERIFIED),
        ("Điều 328 BLDS 2015", VERIFIED),
        ("Khoản 1 Điều 132 Luật Nhà ở 2014", WRONG_LAW_VERSION),
        ("Điều 10 Thông tư 16/2014/TT-BCT", WRONG_LAW_VERSION),
        ("Điều 412 Bộ luật Dân sự 2005", WRONG_LAW_VERSION),
        ("Điều 900 Bộ luật Dân sự 2015", NONEXISTENT_ARTICLE),
        ("Điều 131 Bộ luật Dân sự 2015", NOT_IN_CORPUS),  # real, but outside the corpus
        ("Điều 9 Luật Bảo vệ quyền lợi người tiêu dùng 2023", UNREADABLE),
        ("theo quy định của pháp luật", UNREADABLE),
    ],
)
def test_no_rag_citations(reference, status):
    assert check_citation(cite(reference), "no_rag", CORPUS).status == status


def finding(*citations):
    return RiskyClause(
        category="HIDDEN_OR_UNFAIR_PENALTY", severity="low", clause_quote="q", explanation="e",
        suggested_revision="s", citations=list(citations),
    )  # fmt: skip


def test_verified_flag_from_the_llm_is_overwritten():
    original = finding(
        cite("Điều 999 Luật Nhà ở 2023", "LNO2023_D172_K2", verified=True),
        cite("Điều 418 Bộ luật Dân sự 2015", "BLDS2015_D418", verified=False),
    )
    [checked], summary = verify_findings([original], "rag", CORPUS, RETRIEVED)
    assert [c.verified for c in checked.citations] == [False, True]
    assert (summary.total, summary.verified) == (2, 1)
    assert [c.status for c in summary.checks] == [NONEXISTENT_ARTICLE, VERIFIED]
    assert summary.checks[1].article_key == "bộ luật dân sự 2015|418"
    assert original.citations[0].verified is True  # the input is not modified


def test_no_rag_mode_drops_invented_chunk_ids():
    [checked], _ = verify_findings(
        [finding(cite("Điều 418 Bộ luật Dân sự 2015", "BLDS2015_D418"))], "no_rag", CORPUS
    )
    assert checked.citations[0].chunk_id is None
    assert checked.citations[0].verified is True


def test_no_citations():
    _, summary = verify_findings([finding()], "rag", CORPUS, RETRIEVED)
    assert (summary.total, summary.verified) == (0, 0)
