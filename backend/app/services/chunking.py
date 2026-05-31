"""Chunk cleaned institutional text for vector indexing."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import settings
from app.services.text_cleaner import split_into_chunks


@dataclass
class TextChunk:
    text: str
    chunk_index: int
    char_start: int


def chunk_document_text(text: str) -> list[TextChunk]:
    raw_chunks = split_into_chunks(
        text,
        max_chars=settings.chunk_max_chars,
        overlap=settings.chunk_overlap,
    )
    return [
        TextChunk(
            text=c["text"],
            chunk_index=c["chunk_index"],
            char_start=c["char_start"],
        )
        for c in raw_chunks
    ]
