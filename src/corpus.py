"""Loads and validates the legal corpus, and parses article references.

The corpus is a curated educational reference, not an official legal database.
"""

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import PROJECT_ROOT

CORPUS_PATH = PROJECT_ROOT / "data" / "legal_corpus.jsonl"


class CorpusError(Exception):
    """The corpus file is missing or invalid."""


class LegalChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(pattern=r"^[A-Z0-9_]+$")
    law_name: str = Field(min_length=1)
    law_code: str = Field(min_length=1)
    article_ref: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=1)
    text: str = Field(min_length=20)
    note: str = Field(min_length=1)


@dataclass(frozen=True)
class ArticleRef:
    """A parsed reference. `law` is a normalized title with its year, or None if unreadable."""

    law: str | None
    article: str | None
    clause: str | None = None
    point: str | None = None

    @property
    def article_key(self) -> str | None:
        return f"{self.law}|{self.article}" if self.law and self.article else None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


# Order matters: "bộ luật dân sự" must be tried before the bare "luật ..." titles.
_LAW_TITLES = [
    ("bộ luật dân sự", r"(?:bộ )?luật dân sự|\bblds\b"),
    ("luật nhà ở", r"luật nhà ở"),
    ("luật cư trú", r"luật cư trú"),
    ("hiến pháp", r"hiến pháp"),
]
_LAW_CODES = {
    "91/2015/qh13": "bộ luật dân sự 2015",
    "33/2005/qh11": "bộ luật dân sự 2005",
    "27/2023/qh15": "luật nhà ở 2023",
    "65/2014/qh13": "luật nhà ở 2014",
    "68/2020/qh14": "luật cư trú 2020",
    "81/2006/qh11": "luật cư trú 2006",
}


def parse_article_ref(reference: str) -> ArticleRef:
    """Parse "Khoản 2 Điều 172 Luật Nhà ở 2023" and its common variants.

    A law named without a year or number is unreadable on purpose: it does not say which version
    applies. So is a reference that names several articles.
    """
    text = normalize(reference)
    law = None
    circular = re.search(r"\d+/\d{4}/tt-[a-zđ]+", text)
    code = re.search(r"\d+/\d{4}/qh\d+", text)
    if circular:
        law = f"thông tư {circular[0]}"
    elif code and code[0] in _LAW_CODES:
        law = _LAW_CODES[code[0]]
    else:
        for title, pattern in _LAW_TITLES:
            if found := re.search(rf"(?:{pattern})\D{{0,25}}((?:19|20)\d{{2}})\b", text):
                law = f"{title} {found[1]}"
                break

    articles = re.findall(r"điều (\d+)(?:\.(\d+))?", text)
    if len({number for number, _ in articles}) != 1:
        return ArticleRef(law, None)
    article, dotted_clause = articles[0]
    clause = re.search(r"khoản (\d+)", text)
    point = re.search(r"điểm ([a-zđ])\b", text)
    return ArticleRef(
        law, article, clause[1] if clause else dotted_clause or None, point[1] if point else None
    )


def load_corpus(path: Path = CORPUS_PATH) -> list[LegalChunk]:
    chunks: list[LegalChunk] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise CorpusError(f"Corpus file not found: {path}") from None
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            chunk = LegalChunk.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise CorpusError(f"{path.name}, line {number}: {exc}") from exc
        parsed = parse_article_ref(chunk.article_ref)
        if parsed.article_key is None:
            raise CorpusError(f"{path.name}, line {number}: unreadable article_ref")
        if parse_article_ref(f"Điều 1 {chunk.law_name}").law != parsed.law:
            raise CorpusError(f"{path.name}, line {number}: article_ref names a different law")
        chunks.append(chunk)
    if not chunks:
        raise CorpusError(f"{path} contains no chunks")
    _require_unique("chunk_id", [c.chunk_id for c in chunks])
    _require_unique("article_ref", [normalize(c.article_ref) for c in chunks])
    return chunks


def _require_unique(field: str, values: Sequence[str]) -> None:
    duplicates = sorted({v for v in values if values.count(v) > 1})
    if duplicates:
        raise CorpusError(f"Duplicate {field}: {', '.join(duplicates)}")
