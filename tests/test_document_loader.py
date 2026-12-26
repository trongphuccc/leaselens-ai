"""Upload tests: type detection, PDF text, scans, limits and the photo pipeline. No network."""

import io

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas

from scripts.generate_sample_contracts import (
    OUTPUT_DIR,
    PDF_CLAUSES,
    PDF_NAME,
    PHOTO_LINES,
    PHOTO_NAME,
)
from src import document_loader
from src.auditor import LeaseAuditor, split_clauses
from src.corpus import load_corpus
from src.document_loader import (
    MAX_PDF_PAGES,
    FileTooLargeError,
    InputValidationError,
    detect_file_type,
    extract_pdf_text,
    image_mime_type,
    normalize_text,
)
from src.llm_client import LLMResult, Transcript
from src.pii_redactor import redact_pii
from src.retriever import HashingEmbedder, HybridRetriever
from src.schemas import LLMContractAuditResponse

SAMPLE_PDF = (OUTPUT_DIR / PDF_NAME).read_bytes()
SAMPLE_PHOTO = (OUTPUT_DIR / PHOTO_NAME).read_bytes()
LONG_TEXT = "Dieu 1. Gia thue phong la 3.000.000 dong moi thang, tra vao ngay 05 hang thang, co bien nhan."


def make_image(fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buffer, format=fmt)
    return buffer.getvalue()


def make_pdf(*pages):
    """One page per item: a string is drawn as text, None becomes a scanned image."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer)
    for page in pages:
        if page is None:
            canvas.drawInlineImage(Image.new("RGB", (16, 16), "gray"), 50, 500, 400, 300)
        else:
            canvas.drawString(20, 700, page)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


# --- Type detection ---


@pytest.mark.parametrize(
    ("fmt", "mime"), [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")]
)
def test_images(fmt, mime):
    assert detect_file_type(make_image(fmt)) == "image"
    assert image_mime_type(make_image(fmt)) == mime


def test_pdf_is_detected_by_content():
    assert detect_file_type(SAMPLE_PDF) == "pdf"


@pytest.mark.parametrize(
    "data",
    [b"", b"plain text", make_image("GIF"), make_image()[:40], b"PK\x03\x04 docx"],
    ids=["empty", "text", "gif", "truncated png", "docx"],
)
def test_unsupported_files(data):
    with pytest.raises(InputValidationError):
        detect_file_type(data)


def test_size_limit(monkeypatch):
    monkeypatch.setattr(document_loader, "MAX_FILE_BYTES", len(SAMPLE_PDF))
    assert detect_file_type(SAMPLE_PDF) == "pdf"
    with pytest.raises(FileTooLargeError):
        detect_file_type(SAMPLE_PDF + b"\0")


# --- PDF ---


def test_sample_pdf_text_is_complete():
    text = extract_pdf_text(SAMPLE_PDF)
    for _, clause in PDF_CLAUSES:
        assert clause in " ".join(text.split())
    assert len(split_clauses(text)) == len(PDF_CLAUSES)
    assert len(PdfReader(io.BytesIO(SAMPLE_PDF)).pages) == 1


def test_every_page_is_read():
    text = extract_pdf_text(make_pdf(LONG_TEXT, "Dieu 2. Tien coc"))
    assert "Dieu 1." in text and "Dieu 2." in text


@pytest.mark.parametrize("pages", [(None,), ("Trang 1",), ("",)], ids=["scan", "short", "blank"])
def test_pdf_without_text_asks_for_photos(pages):
    with pytest.raises(InputValidationError, match="photo or screenshot"):
        extract_pdf_text(make_pdf(*pages))


def test_partly_scanned_pdf_is_not_silently_truncated():
    with pytest.raises(InputValidationError, match="Page 2 of this PDF is a scan"):
        extract_pdf_text(make_pdf(LONG_TEXT, None))
    assert extract_pdf_text(make_pdf(LONG_TEXT, ""))  # a blank last page is harmless


def test_page_limit():
    assert extract_pdf_text(make_pdf(*[LONG_TEXT] * MAX_PDF_PAGES))
    with pytest.raises(InputValidationError, match="16 pages"):
        extract_pdf_text(make_pdf(*[LONG_TEXT] * (MAX_PDF_PAGES + 1)))


def test_locked_and_damaged_pdfs():
    writer = PdfWriter(clone_from=io.BytesIO(SAMPLE_PDF))
    writer.encrypt("secret", algorithm="AES-256")
    locked = io.BytesIO()
    writer.write(locked)
    with pytest.raises(InputValidationError, match="password"):
        extract_pdf_text(locked.getvalue())
    with pytest.raises(InputValidationError, match="damaged"):
        extract_pdf_text(b"%PDF-1.7 garbage")


# --- Text clean-up ---


def test_a_name_split_by_the_margin_is_fully_masked():
    page = (
        "Hợp đồng này được lập giữa bên cho thuê là Ông Nguyễn Minh\n"
        "Quân và bên thuê có tên ghi ở phần dưới đây của hợp đồng."
    )
    assert "Quân" in redact_pii(page)[0]  # the leak that normalize_text prevents
    redacted, _ = redact_pii(normalize_text(page))
    assert "Quân" not in redacted and "[NAME_1] và bên thuê" in redacted


def test_only_wrapped_lines_are_joined():
    text = (
        "Bên A:  Ông Nguyễn Văn Mẫu\n"
        "Điều 1. Giá thuê phòng là 3.000.000 đồng mỗi tháng, trả vào ngày 05\n"
        "hằng tháng.\n\n\n\n"
        "Điều 2. Bên B giữ gìn vệ sinh chung và không gây ồn sau 22 giờ đêm\n"
        "- không nuôi chó mèo\n"
    )
    assert normalize_text(text) == (
        "Bên A: Ông Nguyễn Văn Mẫu\n"
        "Điều 1. Giá thuê phòng là 3.000.000 đồng mỗi tháng, trả vào ngày 05 hằng tháng.\n\n"
        "Điều 2. Bên B giữ gìn vệ sinh chung và không gây ồn sau 22 giờ đêm\n"
        "- không nuôi chó mèo"
    )


def test_text_is_normalized_to_composed_characters():
    assert normalize_text("Thue\u0302 pho\u0300ng") == "Thuê phòng"


# --- Photos: transcription, then the same pipeline as text ---


class FakeVisionClient:
    def __init__(self, transcript):
        self.transcript = transcript
        self.images, self.prompts = [], []

    def transcribe(self, image, mime_type):
        self.images.append((image, mime_type))
        return Transcript(self.transcript, 100.0, input_tokens=1000, output_tokens=300)

    def generate(self, system_instruction, user_text):
        self.prompts.append(user_text)
        response = LLMContractAuditResponse(
            has_unfair_clauses=False, overall_risk="FAIR", risk_score=5, summary="Ổn.",
            findings=[], missing_protections=[],
        )  # fmt: skip
        return LLMResult(response, "fake-model", 42.0, input_tokens=10, output_tokens=5)


def make_auditor(client, mode="rag"):
    corpus = load_corpus()
    return LeaseAuditor(client, corpus, mode, HybridRetriever(corpus, HashingEmbedder()))


def test_photo_is_transcribed_redacted_and_audited():
    client = FakeVisionClient("\n".join(PHOTO_LINES))
    result = make_auditor(client).audit_file(SAMPLE_PHOTO)
    assert client.images == [(SAMPLE_PHOTO, "image/png")]
    for value in ("Lê Ngọc Mai", "Phạm Gia Huy", "079185004321", "0900 778 899"):
        assert value not in client.prompts[0]
        assert value not in result.model_dump_json()
    assert result.source_type == "image" and result.retrieved_chunks
    assert result.pii_redacted_counts == {"CCCD": 2, "PHONE": 2, "NAME": 2}
    assert (result.latency_ms, result.input_tokens, result.output_tokens) == (142.0, 1010, 305)


def test_photo_mode_can_be_overridden():
    auditor = make_auditor(FakeVisionClient("\n".join(PHOTO_LINES)))
    assert auditor.audit_image(SAMPLE_PHOTO).mode == "rag"
    result = auditor.audit_image(SAMPLE_PHOTO, mode="no_rag")
    assert (result.mode, result.retrieved_chunks) == ("no_rag", [])


@pytest.mark.parametrize("transcript", ["", "Ảnh mèo"])
def test_unreadable_photo_stops_before_the_audit(transcript):
    client = FakeVisionClient(transcript)
    with pytest.raises(InputValidationError, match="No contract text"):
        make_auditor(client).audit_image(SAMPLE_PHOTO)
    assert client.prompts == []


def test_pdf_never_uses_vision():
    client = FakeVisionClient("")
    result = make_auditor(client).audit_file(SAMPLE_PDF)
    assert client.images == [] and result.source_type == "pdf"
    assert "Nguyễn Minh Quân" not in client.prompts[0] and "Trần Thu Hà" not in client.prompts[0]
