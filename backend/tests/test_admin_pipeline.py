from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.services.admin.knowledge_base_pipeline import ingest_document_into_knowledge_base
from app.services.document_ingestion import DocumentType


def _extraction():
    return SimpleNamespace(
        document_type=DocumentType.PDF,
        extracted_text="Service:\n  Enrollment",
        page_count=1,
        extraction_method="digital",
        structured=None,
    )


def _chunk():
    return SimpleNamespace(text="Service:\n  Enrollment", chunk_index=0, char_start=0)


@patch("app.services.admin.knowledge_base_pipeline.get_knowledge_base_store")
@patch("app.services.admin.knowledge_base_pipeline.chunk_document_text")
@patch("app.services.admin.knowledge_base_pipeline.ingest_document")
def test_document_id_requires_replace_existing(mock_ingest, mock_chunk, mock_store):
    mock_ingest.return_value = _extraction()
    mock_chunk.return_value = [_chunk()]

    with pytest.raises(ValueError, match="replace_existing"):
        ingest_document_into_knowledge_base(
            b"%PDF",
            filename="handbook.pdf",
            content_type="application/pdf",
            document_id="doc-1",
        )

    mock_store.return_value.add_document_chunks.assert_not_called()


@patch("app.services.admin.knowledge_base_pipeline.get_knowledge_base_store")
@patch("app.services.admin.knowledge_base_pipeline.chunk_document_text")
@patch("app.services.admin.knowledge_base_pipeline.ingest_document")
def test_replace_existing_requires_document_id(mock_ingest, mock_chunk, mock_store):
    mock_ingest.return_value = _extraction()
    mock_chunk.return_value = [_chunk()]

    with pytest.raises(ValueError, match="document_id"):
        ingest_document_into_knowledge_base(
            b"%PDF",
            filename="handbook.pdf",
            content_type="application/pdf",
            replace_existing=True,
        )

    mock_store.return_value.add_document_chunks.assert_not_called()
