"""Local, rule-based PII masking that runs before any contract text leaves the machine.

Masks emails, bank accounts, CCCD/CMND, phone numbers and party names. Postal addresses are not
masked: they have no reliable pattern, so callers should not assume the output is anonymous.
"""

import re
import unicodedata

from src.schemas import PiiRedactionReport

_UPPER = "".join(c for c in map(chr, range(0x41, 0x1EFA)) if c.isupper() and c.isalpha()
                 and unicodedata.name(c, "").startswith("LATIN"))  # fmt: skip

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

# The gap may not contain digits, so an unrelated number further along is never captured.
BANK = re.compile(
    r"\b(?:STK|số tài khoản|tài khoản(?: ngân hàng)?|TK)\b(?P<gap>[^\d\n]{0,40})"
    r"(?P<value>\d(?:[ .\-]?\d){5,18})(?!\d)",
    re.IGNORECASE,
)
ID_WITH_KEYWORD = re.compile(
    r"\b(?:CCCD|CMND|CMTND|căn cước|chứng minh(?: nhân dân| thư)?|định danh|giấy tờ tùy thân)\b"
    r"(?P<gap>[^\d\n]{0,40})(?P<value>\d(?:[ .]?\d){11}|\d(?:[ .]?\d){8})(?!\d)",
    re.IGNORECASE,
)
# Every CCCD starts with 0 (province codes 001-096) and no money amount does.
BARE_CCCD = re.compile(r"(?<![\d.,])(?P<value>0\d{11})(?!\d)")
PHONE = re.compile(
    r"(?<![\d.,+])(?P<value>(?:\(\+84\)|\+84|0084)[ .\-]?0?[35789]\d(?:[ .\-]?\d){7}"
    r"|84[35789]\d{8}"
    r"|0(?:[35789]\d|2\d{2})(?:[ .\-]?\d){7})(?!\d)"
)

_CURRENCY_AFTER = re.compile(r"\s*(?:đồng|đ\b|vnđ|vnd|triệu|nghìn|/\s*tháng)", re.IGNORECASE)
_MONEY_WORD = re.compile(r"tiền|giá|cọc|phí|phạt", re.IGNORECASE)
_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+")

_WORD = rf"[{_UPPER}]\w*"
# Labels of the next field on the same line, which are capitalized but not part of a name.
_NOT_NAME = (
    r"(?!(?:CCCD|CMND|CMTND|SĐT|ĐT|STK|TK|Số|Địa|Điện|Email|Ngày|Nơi|Hiện|Thường|Quốc|Chức|Là|Và"
    r"|Căn|Đại|Công|Sinh(?= năm| ngày))\b)"
)
_HONORIFIC = r"(?:(?:Ông/Bà|Ông|Bà|Anh|Chị)[ \t]*:?[ \t]*)?"
_FULL_NAME = rf"(?P<value>{_NOT_NAME}{_WORD}(?:[ \t]+{_NOT_NAME}{_WORD}){{1,5}})"
_ANY_NAME = rf"(?P<value>{_NOT_NAME}{_WORD}(?:[ \t]+{_NOT_NAME}{_WORD}){{0,5}})"
# "(?i:...)" keeps the labels case-insensitive while the name itself must be capitalized.
NAMES = [
    # A label that is always followed by a person accepts a single-word name.
    re.compile(rf"\b(?i:Ông/Bà|Ông|Bà|Họ và tên|Họ tên)[ \t]*:[ \t]*{_HONORIFIC}{_ANY_NAME}"),
    # A party label can also introduce an obligation ("Bên A: Có trách nhiệm..."), so it needs a
    # full name of two or more capitalized words.
    re.compile(
        rf"\b(?i:Bên [AB](?:[ \t]*\([^)\n]*\))?|Bên cho thuê|Bên thuê|(?:Người )?đại diện)"
        rf"[ \t]*(?::|(?i:là)\b)[ \t]*{_HONORIFIC}{_FULL_NAME}"
    ),
    # "Ông Nguyễn Văn A" without a colon. "Bà Rịa" is a place.
    re.compile(rf"\b(?i:Ông/Bà|Ông|Bà)[ \t]+(?!Rịa\b){_FULL_NAME}"),
]


def _is_money(text: str, match: re.Match[str]) -> bool:
    value = match["value"]
    if value.startswith("0"):
        return False
    if _CURRENCY_AFTER.match(text, match.end("value")):
        return True
    return bool(_THOUSANDS.fullmatch(value) and _MONEY_WORD.search(match["gap"]))


def redact_pii(text: str) -> tuple[str, PiiRedactionReport]:
    """Return the masked text and a report. Counts are masked occurrences, not distinct values.

    A repeated value keeps the same placeholder, so the LLM can still tell the parties apart.
    """
    text = unicodedata.normalize("NFC", text)
    report = PiiRedactionReport()
    tokens: dict[tuple[str, str], str] = {}

    def token(kind: str, value: str) -> str:
        # Formatting differences ("0912 345 678" / "0912345678") are the same value.
        key = value.casefold() if kind in ("EMAIL", "NAME") else re.sub(r"\D", "", value)
        if (kind, key) not in tokens:
            number = sum(k == kind for k, _ in tokens) + 1
            tokens[kind, key] = f"[{kind}_{number}]"
            report._originals[f"[{kind}_{number}]"] = value
        report.counts[kind] = report.counts.get(kind, 0) + 1
        return tokens[kind, key]

    def mask(pattern: re.Pattern[str], kind: str, check_money: bool = False) -> None:
        nonlocal text

        def replace(match: re.Match[str]) -> str:
            if check_money and _is_money(text, match):
                return match[0]
            start = match.start("value") - match.start()
            end = match.end("value") - match.start()
            return match[0][:start] + token(kind, match["value"]) + match[0][end:]

        text = pattern.sub(replace, text)

    text = EMAIL.sub(lambda m: token("EMAIL", m[0]), text)
    mask(BANK, "BANK_ACCOUNT", check_money=True)
    mask(ID_WITH_KEYWORD, "CCCD", check_money=True)
    mask(BARE_CCCD, "CCCD")
    mask(PHONE, "PHONE")
    for pattern in NAMES:
        mask(pattern, "NAME")
    # Full names found above usually reappear without a label, e.g. under the signatures.
    names = [v for k, v in report._originals.items() if k.startswith("[NAME_") and " " in v]
    for name in sorted(names, key=len, reverse=True):
        mask(re.compile(rf"(?<!\w)(?P<value>{re.escape(name)})(?!\w)", re.IGNORECASE), "NAME")
    return text, report


def restore_pii(text: str, report: PiiRedactionReport) -> str:
    """Put the original values back, for local display only."""
    return re.sub(r"\[[A-Z_]+_\d+\]", lambda m: report._originals.get(m[0], m[0]), text)
