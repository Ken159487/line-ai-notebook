from __future__ import annotations

import re
from pathlib import PurePath

SEARCH_INDEX_VERSION = 2

_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")
_TOKEN_SPLIT_RE = re.compile(r"[\s,，。；;：:！？!?/]+")
_WORD_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def canonical_file_metadata(file_name: str) -> str:
    """Build language-independent searchable identity fields for every file."""

    raw = file_name.strip()
    if not raw:
        return ""
    path = PurePath(raw)
    stem = path.stem
    suffix = path.suffix.lstrip(".")
    normalized = re.sub(r"[^0-9A-Za-z\u3400-\u9fff]+", "", stem).casefold()
    identifiers = " ".join(
        dict.fromkeys(re.findall(r"[A-Za-z]+[A-Za-z0-9._-]*|\d+", stem))
    )
    return "\n".join(
        part
        for part in (
            f"檔名：{raw}",
            f"檔名主體：{stem}" if stem else "",
            f"副檔名：{suffix}" if suffix else "",
            f"檔名正規化：{normalized}" if normalized else "",
            f"檔名識別碼：{identifiers}" if identifiers else "",
        )
        if part
    )


def cjk_bigrams(text: str) -> list[str]:
    bigrams: list[str] = []
    for match in _CJK_RUN_RE.finditer(text):
        value = match.group(0)
        if len(value) == 1:
            bigrams.append(value)
        else:
            bigrams.extend(value[index : index + 2] for index in range(len(value) - 1))
    return bigrams


def prepare_fts_text(text: str) -> str:
    """Append tokenized CJK bigrams while preserving the original source text."""
    bigrams = cjk_bigrams(text)
    if not bigrams:
        return text
    return f"{text}\n{' '.join(bigrams)}"


def prepare_fts_query(query: str) -> str:
    """Build an FTS OR-query, tokenizing CJK and ASCII runs independently.

    A whitespace-delimited token is not necessarily single-language: Chinese
    sentences routinely glue an English word or abbreviation directly onto
    surrounding CJK text with no separating space (e.g. 有一張dashboard的圖片).
    Extracting both the CJK bigrams and any embedded ASCII word from every
    token (instead of only tokenizing a token that is purely one or the
    other) keeps such an English term searchable.
    """

    tokens = [token for token in _TOKEN_SPLIT_RE.split(query) if token]
    terms: list[str] = []
    for token in tokens[:16]:
        terms.extend(cjk_bigrams(token))
        terms.extend(
            match.group(0)
            for match in _WORD_RUN_RE.finditer(token)
            if len(match.group(0)) >= 2
        )
    unique_terms = list(dict.fromkeys(term for term in terms if term))
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique_terms)
