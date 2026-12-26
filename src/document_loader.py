"""Turns uploaded files into contract text. Files are identified by content, never by name."""

import io
import re
import unicodedata
from typing import Literal

from PIL import Image
from pypdf import PdfReader

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 15
# Less text than this is not a contract: a scanned PDF, or a photo nobody can read.
MIN_TEXT_CHARS = 80
IMAGE_MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
# Lines this long, relative to the longest one, were cut by the page margin.
WRAPPED_LINE_RATIO = 0.7

FileType = Literal["pdf", "image"]

_NEW_ITEM = re.compile(r"(?:Điều|Mục)\s+\d+|\d{1,2}[.)]\s|[-+•*]\s", re.IGNORECASE)


class InputValidationError(ValueError):
    """The contract is not acceptable. The message is safe to show to the user."""


class FileTooLargeError(InputValidationError):
    """The upload is over MAX_FILE_BYTES."""


def detect_file_type(data: bytes) -> FileType:
    if not data:
        raise InputValidationError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise FileTooLargeError(f"The file is larger than {MAX_FILE_BYTES // 1024**2} MB.")
    if b"%PDF-" in data[:1024]:
        return "pdf"
    image_mime_type(data)
    return "image"


def image_mime_type(data: bytes) -> str:
    """Return the MIME type of a PNG, JPEG or WEBP image, and reject anything else."""
    try:
        with Image.open(io.BytesIO(data), formats=list(IMAGE_MIME_TYPES)) as image:
            image.verify()
            return IMAGE_MIME_TYPES[image.format]
    except Exception as exc:  # Pillow raises many types for corrupt input
        raise InputValidationError("Upload a valid PDF, PNG, JPG or WEBP file.") from exc


def extract_pdf_text(data: bytes) -> str:
    """Return the selectable text of every page, or explain why the PDF cannot be used."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise InputValidationError("This PDF is password-protected. Upload an unlocked copy.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise InputValidationError(
                f"This PDF has {len(reader.pages)} pages. The limit is {MAX_PDF_PAGES}."
            )
        pages = [(page.extract_text() or "", len(page.images)) for page in reader.pages]
    except InputValidationError:
        raise
    except Exception as exc:  # pypdf raises many types for corrupt input
        raise InputValidationError("This PDF is damaged and cannot be read.") from exc

    text = "\n\n".join(filter(None, (normalize_text(page) for page, _ in pages)))
    if len(text) < MIN_TEXT_CHARS:
        raise InputValidationError(
            "This PDF has no selectable text, so it is probably a scan. "
            "Upload a photo or screenshot of each page instead."
        )
    # Auditing only the readable pages would silently skip clauses.
    scanned = [str(n) for n, (page, images) in enumerate(pages, 1) if images and not page.strip()]
    if scanned:
        raise InputValidationError(
            f"Page {', '.join(scanned)} of this PDF is a scan without selectable text. "
            "Upload a photo or screenshot of each page instead."
        )
    return text


def normalize_text(text: str) -> str:
    """Clean up spacing and rejoin lines that were cut by the page margin.

    Rejoining matters for privacy: the PII redactor reads names within one line, so a name split
    over two lines would only be half masked.
    """
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    width = max(map(len, lines), default=0)
    joined: list[str] = []
    previous = ""
    for line in lines:
        wrapped = len(previous) >= WRAPPED_LINE_RATIO * width and previous[-1:] not in ".;:!?"
        if previous and line and wrapped and not _NEW_ITEM.match(line):
            joined[-1] += f" {line}"
        else:
            joined.append(line)
        previous = line
    return re.sub(r"\n{3,}", "\n\n", "\n".join(joined)).strip()
