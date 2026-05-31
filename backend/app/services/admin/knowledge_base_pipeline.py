"""
Admin knowledge-base creation flow.

Upload → extract (OCR/PDF) → clean → chunk → embed → ChromaDB

Runs at deployment, policy updates, and admin maintenance — not during student Q&A.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.services.chunking import chunk_document_text
from app.services.chroma_store import get_knowledge_base_store
from app.models.schemas import DocumentFieldSchema, StructuredDocumentSchema
from app.services.document_ingestion import ingest_document


@dataclass
class KnowledgeBaseIngestResult:
    document_id: str
    document_type: str
    source_filename: str
    title: str
    chunks_indexed: int
    page_count: int
    extraction_method: str
    extracted_text_preview: str
    structured: StructuredDocumentSchema


def _structured_response(result) -> StructuredDocumentSchema:
    structured = result.structured
    if structured is None:
        return StructuredDocumentSchema(fields=[], formatted_text=result.extracted_text)
    return StructuredDocumentSchema(
        fields=[DocumentFieldSchema(**f.to_dict()) for f in structured.fields],
        formatted_text=structured.formatted_text,
    )


def extract_document_preview(
    file_bytes: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> dict:
    """Extract and clean text only (no ChromaDB write). For admin preview."""
    result = ingest_document(file_bytes, filename=filename, content_type=content_type)
    return {
        "document_type": result.document_type.value,
        "extracted_text": result.extracted_text,
        "page_count": result.page_count,
        "extraction_method": result.extraction_method,
        "structured": _structured_response(result),
    }


def ingest_document_into_knowledge_base(
    file_bytes: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    title: str | None = None,
    replace_existing: bool = False,
    document_id: str | None = None,
) -> KnowledgeBaseIngestResult:
    """
    Full admin pipeline: OCR/PDF extraction through ChromaDB indexing.
    """
    extraction = ingest_document(file_bytes, filename=filename, content_type=content_type)
    chunks = chunk_document_text(extraction.extracted_text)

    if not chunks:
        raise ValueError("No chunks produced from extracted text.")

    doc_id = document_id or str(uuid.uuid4())
    display_title = title or filename or "Untitled document"
    store = get_knowledge_base_store()

    if document_id and not replace_existing:
        raise ValueError("document_id can only be used when replace_existing is true.")
    if replace_existing and not document_id:
        raise ValueError("replace_existing requires document_id.")

    if replace_existing and document_id:
        store.delete_document(document_id)

    indexed = store.add_document_chunks(
        document_id=doc_id,
        title=display_title,
        source_filename=filename or "unknown",
        document_type=extraction.document_type.value,
        chunks=chunks,
    )

    preview = extraction.extracted_text[:500]
    if len(extraction.extracted_text) > 500:
        preview += "..."

    return KnowledgeBaseIngestResult(
        document_id=doc_id,
        document_type=extraction.document_type.value,
        source_filename=filename or "unknown",
        title=display_title,
        chunks_indexed=indexed,
        page_count=extraction.page_count,
        extraction_method=extraction.extraction_method,
        extracted_text_preview=preview,
        structured=_structured_response(extraction),
    )
