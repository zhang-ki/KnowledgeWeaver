"""Input hygiene and token preservation prior to intent recognition (T04)."""

from __future__ import annotations

import re
import unicodedata

from .models import MAX_ENTITIES, MAX_ENTITY_LENGTH, PreprocessedInput

# Purely structural extractors for preserving exact literals/identifiers (NOT intent routing).
_QUOTED_LITERAL_RE = re.compile(r"`([^`\n]{1,100})`|\"([^\"\n]{1,100})\"|「([^」\n]{1,100})」")
_FILENAME_RE = re.compile(
    r"(?<![\w/\\.-])[\w./\\-]+\.(?:py|md|pdf|docx|txt|html|htm|json|yaml|yml|toml|java|ts|tsx|js|jsx|sql|zip)\b",
    re.IGNORECASE,
)
_QUALIFIED_SYMBOL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b"
)
_CODE_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[0-9]+[A-Za-z0-9]*|"
    r"[a-z]+_[a-z0-9_]+|[A-Z]{2,}_[A-Z0-9_]+|[A-Z]{2,}-[0-9]{2,})\b"
)
_NUMERIC_OR_VERSION_RE = re.compile(
    r"^(?:[vV]?\d+(?:\.\d+){0,3}(?:-[A-Za-z0-9]+)?|"
    r"\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?|"
    r"[A-Za-z]{2,10}-\d{1,8})$"
)


def _is_cjk_or_letter(ch: str) -> bool:
    return ch.isalpha() or "\u4e00" <= ch <= "\u9fff"


def _is_meaningful_char(ch: str) -> bool:
    return ch.isdigit() or _is_cjk_or_letter(ch)


def _is_control_or_format(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category in {"Cc", "Cf", "Cs"}


def _extract_preserved_tokens(text: str) -> list[str]:
    """Collect exact literals, filenames, and case-sensitive code tokens to protect from rewriting."""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = raw.strip()[:MAX_ENTITY_LENGTH]
        if cleaned and cleaned not in seen and len(tokens) < MAX_ENTITIES:
            seen.add(cleaned)
            tokens.append(cleaned)

    for match in _QUOTED_LITERAL_RE.finditer(text):
        for group in match.groups():
            if group:
                _add(group)
    for pattern in (_FILENAME_RE, _QUALIFIED_SYMBOL_RE, _CODE_IDENTIFIER_RE):
        for match in pattern.finditer(text):
            _add(match.group(0))
    return tokens


def preprocess_input(text: str) -> PreprocessedInput:
    """Validate query hygiene while preserving valid numeric/version/code queries.

    Replaces the legacy ``_has_semantic_query`` check so valid queries such as
    ``404``, ``2026``, ``3.11``, or ``v2.0`` remain meaningful while blank,
    punctuation-only (``???``), control-only, or repeated-character noise
    (``aaaaaa``, ``00000000``) is rejected without attaching prior memory.
    """
    original = text
    # Strip invisible control characters except normal whitespace.
    cleaned_chars = [ch for ch in text if not _is_control_or_format(ch) or ch in {"\n", "\t"}]
    normalized = " ".join("".join(cleaned_chars).split()).strip()
    if not normalized:
        return PreprocessedInput(
            original_query=original,
            normalized_query="",
            is_meaningful=False,
            noise_reason="empty",
        )

    meaningful_chars = [ch for ch in normalized if _is_meaningful_char(ch)]
    if not meaningful_chars:
        return PreprocessedInput(
            original_query=original,
            normalized_query=normalized,
            is_meaningful=False,
            noise_reason="punctuation_only",
        )

    # Filter pure repeated-character noise such as "aaaaaa" or "00000000" (len >= 5, 1 unique char).
    non_space = [ch for ch in normalized if not ch.isspace()]
    if (
        len(meaningful_chars) >= 5
        and len({ch.casefold() for ch in meaningful_chars}) == 1
        and len(meaningful_chars) >= len(non_space) * 0.7
    ):
        return PreprocessedInput(
            original_query=original,
            normalized_query=normalized,
            is_meaningful=False,
            noise_reason="repeated_noise",
        )

    # Reject long symbol/punctuation floods with tiny stray alphanumerics (e.g. "????????a???????").
    if len(non_space) >= 10 and len(meaningful_chars) <= 2 and (len(meaningful_chars) / len(non_space)) < 0.2:
        return PreprocessedInput(
            original_query=original,
            normalized_query=normalized,
            is_meaningful=False,
            noise_reason="punctuation_only",
        )

    is_numeric_or_code = bool(
        _NUMERIC_OR_VERSION_RE.fullmatch(normalized)
        or (all(ch.isdigit() or ch in ".-_:/vV" for ch in normalized) and any(ch.isdigit() for ch in normalized))
    )
    preserved = _extract_preserved_tokens(normalized)
    if is_numeric_or_code and normalized not in preserved and len(preserved) < MAX_ENTITIES:
        preserved.append(normalized)

    return PreprocessedInput(
        original_query=original,
        normalized_query=normalized,
        is_meaningful=True,
        noise_reason=None,
        is_numeric_or_code_token=is_numeric_or_code,
        preserved_tokens=preserved,
    )


def has_semantic_query(text: str) -> bool:
    """Drop-in replacement for legacy ``_has_semantic_query``."""
    return preprocess_input(text).is_meaningful
