"""API and web UI tests. No network: Gemini is replaced by fakes."""

import io
import json
import re

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from eval.run_eval import load_contracts
from scripts.generate_sample_contracts import PDF_CLAUSES, PHOTO_LINES
from src import __version__
from src.corpus import load_corpus, normalize
from src.llm_client import (
    LLMClientError,
    LLMResponseError,
    LLMResult,
    LLMUnavailableError,
    Transcript,
)
from src.retriever import HashingEmbedder, HybridRetriever
from src.schemas import ClauseCategory, LLMContractAuditResponse

QUOTE = "Bên B không được khai báo hay làm thủ tục đăng ký tạm trú ở đây."
RESPONSE = {
    "has_unfair_clauses": True,
    "overall_risk": "HIGH_RISK",
    "risk_score": 80,
    "summary": "Có điều khoản cấm đăng ký tạm trú.",
    "findings": [
        {
            "category": "RESIDENCE_REGISTRATION_BAN",
            "severity": "high",
            "clause_quote": QUOTE,
            "explanation": "Đăng ký tạm trú là nghĩa vụ theo luật.",
            "suggested_revision": "Bên A hỗ trợ Bên B đăng ký tạm trú.",
            "citations": [
                {
                    "chunk_id": "LCT2020_D27_K1",
                    "article_ref": "Khoản 1 Điều 27 Luật Cư trú 2020",
                    "relevance_note": "Nêu nghĩa vụ đăng ký.",
                },
                {
                    "chunk_id": None,
                    "article_ref": "Điều 30 Luật Cư trú 2006",
                    "relevance_note": "Luật cũ.",
                },
            ],
        }
    ],
    "missing_protections": ["Biên bản bàn giao"],
}
SAMPLES_DIR = main.PROJECT_ROOT / "docs" / "samples"
PDF = (SAMPLES_DIR / "sample_risky_lease.pdf").read_bytes()
PHOTO = (SAMPLES_DIR / "sample_lease_photo.png").read_bytes()
PII = ("Nguyễn Minh Quân", "Trần Thu Hà", "079098001234", "0900 112 233", "0123456789")


class FakeLLMClient:
    error = None

    def __init__(self):
        self.prompts, self.images = [], []

    def generate(self, system_instruction, user_text):
        self.prompts.append(user_text)
        if self.error:
            raise self.error
        response = LLMContractAuditResponse.model_validate(RESPONSE)
        return LLMResult(response, "fake-model", 42.0, input_tokens=10, output_tokens=5)

    def transcribe(self, image, mime_type):
        self.images.append(mime_type)
        return Transcript("\n".join(PHOTO_LINES), 100.0, input_tokens=1000, output_tokens=300)


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLMClient()
    retriever = HybridRetriever(load_corpus(), HashingEmbedder())
    monkeypatch.setattr(main, "get_llm_client", lambda: fake)
    monkeypatch.setattr(main, "get_retriever", lambda: retriever)
    return fake


@pytest.fixture
def api():
    return TestClient(main.app)


def upload(api, data, name="contract.bin", **form):
    return api.post("/api/audit/file", files={"file": (name, data)}, data=form)


# --- Audits ---


def test_text_audit_returns_only_redacted_text(api, llm):
    text = main.TEXT_SAMPLES[0]["text"]
    response = api.post("/api/audit/text", json={"text": text})
    assert response.status_code == 200
    body = response.json()
    assert (body["mode"], body["source_type"], body["risk_score"]) == ("rag", "text", 80)
    assert all(value in text for value in PII)
    assert not [value for value in PII if value in response.text or value in llm.prompts[0]]
    for token in ("[NAME_1]", "[CCCD_2]", "[PHONE_1]", "[BANK_ACCOUNT_1]"):
        assert token in body["redacted_text"]
    assert body["pii_redacted_counts"]["CCCD"] == 2
    assert len(body["retrieved_chunks"]) == 12


def test_citations_are_checked(api, llm):
    body = api.post("/api/audit/text", json={"text": QUOTE}).json()
    assert [c["verified"] for c in body["findings"][0]["citations"]] == [True, False]
    assert body["citation_verification_summary"]["verified"] == 1


def test_no_rag_audit_works_without_a_retriever(api, llm, monkeypatch):
    def fail():
        raise AssertionError("no_rag must not build the retriever")

    monkeypatch.setattr(main, "get_retriever", fail)
    body = api.post("/api/audit/text", json={"text": QUOTE, "mode": "no_rag"}).json()
    assert (body["mode"], body["retrieved_chunks"]) == ("no_rag", [])
    statuses = [c["status"] for c in body["citation_verification_summary"]["checks"]]
    assert statuses == ["verified", "wrong_law_version"]


def test_pdf_audit(api, llm):
    response = upload(api, PDF, mode="rag")
    assert response.status_code == 200
    assert response.json()["source_type"] == "pdf" and llm.images == []
    assert PDF_CLAUSES[2][1] in response.json()["redacted_text"]
    assert not [value for value in PII if value in response.text or value in llm.prompts[0]]


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_image_audit(api, llm, fmt):
    buffer = io.BytesIO()
    Image.open(io.BytesIO(PHOTO)).resize((124, 137)).save(buffer, format=fmt)
    # The misleading name shows that routing follows the content.
    response = upload(api, buffer.getvalue(), name="contract.pdf", mode="no_rag")
    assert response.status_code == 200
    body = response.json()
    assert (body["source_type"], body["mode"], body["latency_ms"]) == ("image", "no_rag", 142.0)
    assert llm.images == [f"image/{fmt.lower()}"]
    assert QUOTE in body["redacted_text"]
    assert "Lê Ngọc Mai" not in response.text and "Lê Ngọc Mai" not in llm.prompts[0]


# --- Rejected input ---


@pytest.mark.parametrize(
    "body",
    [{}, {"text": "  "}, {"text": "x" * 30_001}, {"text": "hi", "mode": "hybrid"}],
    ids=["missing", "blank", "too long", "unknown mode"],
)
def test_bad_text_requests(api, llm, body):
    response = api.post("/api/audit/text", json=body)
    assert response.status_code == 400 and isinstance(response.json()["detail"], str)
    assert llm.prompts == []


@pytest.mark.parametrize(
    "data", [b"", b"PK\x03\x04 docx", b"%PDF-1.7 broken"], ids=["empty", "docx", "broken pdf"]
)
def test_bad_files(api, llm, data):
    response = upload(api, data)
    assert response.status_code == 400 and isinstance(response.json()["detail"], str)
    assert llm.prompts == []


def test_bad_forms(api, llm):
    assert upload(api, PDF, mode="hybrid").status_code == 400
    assert api.post("/api/audit/file", data={"mode": "rag"}).status_code == 400


@pytest.mark.parametrize("data", [PDF, PHOTO], ids=["pdf", "image"])
def test_oversized_files(api, llm, data):
    response = upload(api, data + b"\0" * main.MAX_FILE_BYTES)
    assert response.status_code == 413 and "10 MB" in response.json()["detail"]
    assert llm.prompts == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (LLMUnavailableError("Gemini call failed after 4 attempt(s): HTTP 503"), 503),
        (LLMResponseError("internal schema dump"), 502),
        (LLMClientError("Gemini API error 400: internal detail"), 502),
    ],
)
def test_llm_errors_become_friendly_json(api, llm, error, status):
    llm.error = error
    response = api.post("/api/audit/text", json={"text": QUOTE})
    assert response.status_code == status
    assert "Gemini" in response.json()["detail"] and "internal" not in response.text


def test_missing_key(api):
    main.get_llm_client.cache_clear()
    response = api.post("/api/audit/text", json={"text": QUOTE, "mode": "no_rag"})
    assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]


# --- Read-only endpoints ---


@pytest.mark.parametrize(("key", "configured"), [("super-secret", True), ("", False)])
def test_health_never_exposes_the_key(api, monkeypatch, tmp_path, key, configured):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setenv("GEMINI_MODEL", "some-model")
    monkeypatch.setattr(main, "CACHE_PATH", tmp_path / "missing.npz")
    response = api.get("/api/health")
    assert response.json() == {
        "status": "ok",
        "version": "1.0.0",
        "model": "some-model",
        "embedding_model": "gemini-embedding-001",
        "corpus_chunks": 25,
        "api_key_configured": configured,
        "embedding_cache_loaded": False,
    }
    assert "super-secret" not in response.text


def test_version_is_consistent():
    pyproject = (main.PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert main.app.version == __version__ == re.search(r'^version = "(.+)"', pyproject, re.M)[1]


def test_corpus_returns_every_excerpt_in_full(api):
    body = api.get("/api/corpus").json()
    expected = [chunk.model_dump() for chunk in load_corpus()]
    assert [{k: v for k, v in c.items() if k != "article_key"} for c in body] == expected
    assert len(body) == 25 and len({c["article_key"] for c in body}) == 18


def test_benchmark_matches_the_saved_report(api):
    report = json.loads(main.REPORT_PATH.read_text(encoding="utf-8"))
    body = api.get("/api/benchmark").json()
    for key in ("metadata", "retrieval_summary", "audit_summary"):
        assert body[key] == report[key]

    summary = report["audit_summary"]["no_rag"]
    counts = summary["citation_status_counts"]
    errors = body["citation_errors"]
    assert len(errors) == summary["n_citations"] - counts["verified"]
    assert sum(e["status"] == "wrong_law_version" for e in errors) == counts["wrong_law_version"]
    circular = next(e for e in errors if "Thông tư" in e["no_rag_ref"])
    assert "09/2023/TT-BCT" in circular["no_rag_ref"]
    assert circular["rag_refs"] == ["Điểm c Khoản 5 Điều 12 Thông tư 60/2025/TT-BCT"]
    assert body["uncited_findings"] == [
        {"contract_id": "risky_17", "category": "ARBITRARY_LANDLORD_TERMINATION"}
    ]


@pytest.mark.parametrize("content", [None, "not json", "{}"])
def test_benchmark_without_a_usable_report(api, monkeypatch, tmp_path, content):
    path = tmp_path / "report.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(main, "REPORT_PATH", path)
    response = api.get("/api/benchmark")
    assert response.status_code == 503 and "benchmark report" in response.json()["detail"]


def shingles(text, size=8):
    words = re.findall(r"\w+", normalize(text))
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def test_samples(api):
    body = api.get("/api/samples").json()
    assert [s["kind"] for s in body["texts"]] == ["risky", "risky", "fair"]
    assert [api.get(s["url"]).headers["content-type"] for s in body["files"]] == [
        "application/pdf",
        "image/png",
    ]
    evaluated = set().union(*(shingles(case.text) for case in load_contracts()))
    pdf_text = " ".join(text for _, text in PDF_CLAUSES)
    for text in [*(s["text"] for s in body["texts"]), pdf_text, " ".join(PHOTO_LINES)]:
        assert not shingles(text) & evaluated


# --- Web UI ---


def test_index_and_the_files_it_links_to(api):
    page = api.get("/")
    assert page.status_code == 200 and "LeaseLens" in page.text
    paths = set(re.findall(r'(?:src|href)="(/[^"]+)"', page.text))
    assert {"/static/styles.css", "/static/app.js", "/assets/eval_rag_vs_norag.png"} <= paths
    assert [path for path in paths if api.get(path).status_code != 200] == []


def test_script_never_parses_text_as_html():
    script = (main.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    banned = r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function"
    assert not re.search(banned, script)


def test_ui_names_every_category():
    script = (main.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert [c.value for c in ClauseCategory if f"{c.value}:" not in script] == []


def test_styles_have_no_gradients():
    assert "gradient" not in (main.STATIC_DIR / "styles.css").read_text(encoding="utf-8")


def test_saved_preview_is_a_redacted_audit_of_the_sample_pdf():
    text = (main.STATIC_DIR / "sample_preview.json").read_text(encoding="utf-8")
    preview = json.loads(text)
    main.ContractAuditResult.model_validate(preview)
    assert (preview["source_type"], preview["mode"]) == ("pdf", "rag")
    assert PDF_CLAUSES[2][1] in preview["redacted_text"]
    assert not [value for value in PII if value in text]
