"""
Clean extracted institutional text for AI / knowledge-base consumption.

Designed so downstream chunking (e.g. ChromaDB) can split on section boundaries.
"""

from __future__ import annotations

import re
from collections import Counter


# Lines that look like section headings (preserved on their own line)
_SECTION_RE = re.compile(
    r"^("
    r"(?:SECTION|ARTICLE|CHAPTER|PART|APPENDIX)\s+[\dIVXLC]+"
    r"|[\d]+\.\s+[A-Z]"
    r"|[A-Z][A-Z0-9\s\-]{2,60}$"
    r")\.?\s*$"
)


def clean_extracted_text(raw: str, *, page_texts: list[str] | None = None) -> str:
    """
    Normalize OCR/PDF output while keeping procedural structure and titles.

    page_texts: optional per-page strings used to detect repeated headers/footers.
    """
    if not raw or not raw.strip():
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _normalize_unicode_spaces(text)
    text = _remove_control_characters(text)
    text = _fix_hyphenated_line_breaks(text)
    text = _collapse_inline_spaces(text)
    text = _merge_soft_line_breaks(text)

    if page_texts:
        text = _strip_repeated_headers_footers(text, page_texts)

    text = _normalize_paragraph_breaks(text)
    text = _ensure_section_spacing(text)
    text = _fix_punctuation_spacing(text)
    return text.strip()


def _remove_control_characters(text: str) -> str:
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)


def _fix_punctuation_spacing(text: str) -> str:
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"(\d)\s*-\s*(\d)", r"\1 – \2", text)
    return text


def _normalize_unicode_spaces(text: str) -> str:
    return re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]", " ", text)


def _fix_hyphenated_line_breaks(text: str) -> str:
    # "proce-\ndure" -> "procedure"
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def _collapse_inline_spaces(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        if _SECTION_RE.match(line.strip()):
            lines.append(line.strip())
        else:
            lines.append(re.sub(r"[ \t]{2,}", " ", line).strip())
    return "\n".join(lines)


def _merge_soft_line_breaks(text: str) -> str:
    """
    Join lines that are clearly continuations (lowercase start, no sentence end).
    Keep hard breaks before section-like lines and after blank lines.
    """
    lines = text.split("\n")
    merged: list[str] = []
    buffer = ""

    def flush():
        nonlocal buffer
        if buffer:
            merged.append(buffer)
            buffer = ""

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            merged.append("")
            continue

        if _SECTION_RE.match(stripped):
            flush()
            merged.append(stripped)
            continue

        if not buffer:
            buffer = stripped
            continue

        if _should_join(buffer, stripped):
            buffer = f"{buffer} {stripped}"
        else:
            flush()
            buffer = stripped

    flush()
    return "\n".join(merged)


def _should_join(previous: str, current: str) -> bool:
    if previous.endswith((".", "!", "?", ":", ";")):
        return False
    if current[0].islower():
        return True
    if len(previous) > 0 and previous[-1].isalnum() and not previous.endswith("."):
        return True
    return False


def _strip_repeated_headers_footers(full_text: str, page_texts: list[str]) -> str:
    """Remove lines that repeat on most pages (typical headers/footers)."""
    line_counts: Counter[str] = Counter()
    page_count = max(len(page_texts), 1)

    for page in page_texts:
        lines = [ln.strip() for ln in page.split("\n") if ln.strip()]
        if not lines:
            continue
        # Only consider first/last 3 lines per page as header/footer candidates
        candidates = set(lines[:3] + lines[-3:])
        for line in candidates:
            if 4 < len(line) < 120:
                line_counts[line] += 1

    threshold = max(2, int(page_count * 0.6))
    repeated = {line for line, count in line_counts.items() if count >= threshold}

    if not repeated:
        return full_text

    cleaned_lines = []
    for line in full_text.split("\n"):
        if line.strip() in repeated:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _normalize_paragraph_breaks(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _ensure_section_spacing(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    for i, line in enumerate(lines):
        if i > 0 and _SECTION_RE.match(line.strip()) and out and out[-1].strip():
            if out[-1] != "":
                out.append("")
        out.append(line)
    return "\n".join(out)


def split_into_chunks(
    text: str,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[dict]:
    """
    Future ChromaDB integration: split on paragraphs/sections with metadata.

    Returns list of {"text": ..., "chunk_index": ..., "char_start": ...}.
    """
    if not text.strip():
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[dict] = []
    current = ""
    char_start = 0
    chunk_index = 0

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(
                {
                    "text": current,
                    "chunk_index": chunk_index,
                    "char_start": char_start,
                }
            )
            chunk_index += 1
            char_start += max(0, len(current) - overlap)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # Single paragraph longer than max_chars — hard split
            for i in range(0, len(para), max_chars - overlap):
                piece = para[i : i + max_chars]
                chunks.append(
                    {
                        "text": piece,
                        "chunk_index": chunk_index,
                        "char_start": char_start + i,
                    }
                )
                chunk_index += 1
            current = ""

    if current:
        chunks.append(
            {
                "text": current,
                "chunk_index": chunk_index,
                "char_start": char_start,
            }
        )

    return chunks
