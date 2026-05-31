"""
Admin routes — knowledge base creation flow only.

OCR / PDF extraction → clean → chunk → embeddings → ChromaDB
"""

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile

from app.config import settings
from app.models.schemas import (
    ErrorResponse,
    ExtractDocumentResponse,
    IngestKnowledgeBaseResponse,
)
from app.services.admin.knowledge_base_pipeline import (
    extract_document_preview,
    ingest_document_into_knowledge_base,
)
from app.services.document_ingestion import (
    EmptyDocumentError,
    UnsupportedDocumentError,
)

router = APIRouter(prefix="/admin/knowledge-base", tags=["Admin — Knowledge Base"])


def require_admin_key(x_admin_key: str | None = Header(None)) -> None:
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=503,
            detail="Admin API key is not configured. Set ASKA_ADMIN_API_KEY on the backend.",
        )
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key.")


async def _read_upload(file: UploadFile) -> bytes:
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.max_upload_bytes // (1024 * 1024)} MB.",
        )
    return content


@router.post(
    "/extract",
    response_model=ExtractDocumentResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="[Admin] Extract text only (preview, no ChromaDB)",
)
async def admin_extract_document(
    file: UploadFile = File(..., description="Handbook, policy PDF, or scanned image"),
    _: None = Depends(require_admin_key),
) -> ExtractDocumentResponse:
    """
    Preview step for admins: run OCR/PDF extraction and cleaning without indexing.

    Use before full ingest, or to verify scan quality.
    """
    content = await _read_upload(file)
    try:
        result = extract_document_preview(
            content,
            filename=file.filename,
            content_type=file.content_type,
        )
    except (UnsupportedDocumentError, EmptyDocumentError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ExtractDocumentResponse(
        status="success",
        flow="admin_extraction",
        document_type=result["document_type"],
        extracted_text=result["extracted_text"],
        page_count=result["page_count"],
        structured=result["structured"],
    )


@router.post(
    "/ingest",
    response_model=IngestKnowledgeBaseResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="[Admin] Full ingest into ChromaDB",
)
async def admin_ingest_document(
    file: UploadFile = File(..., description="Document to add to the knowledge base"),
    title: str | None = Form(None, description="Display title (defaults to filename)"),
    replace_existing: bool = Form(
        False, description="Replace chunks when document_id is provided"
    ),
    document_id: str | None = Form(
        None, description="Existing document ID to update (requires replace_existing)"
    ),
    _: None = Depends(require_admin_key),
) -> IngestKnowledgeBaseResponse:
    """
    Full admin pipeline:

    **Upload → Extract → Clean → Chunk → Embed → ChromaDB**

    Run at deployment, policy updates, and maintenance — not from the student app.
    """
    content = await _read_upload(file)
    try:
        result = ingest_document_into_knowledge_base(
            content,
            filename=file.filename,
            content_type=file.content_type,
            title=title,
            replace_existing=replace_existing,
            document_id=document_id,
        )
    except (UnsupportedDocumentError, EmptyDocumentError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}") from exc

    return IngestKnowledgeBaseResponse(
        status="success",
        flow="admin_knowledge_base_ingest",
        document_id=result.document_id,
        document_type=result.document_type,
        source_filename=result.source_filename,
        title=result.title,
        chunks_indexed=result.chunks_indexed,
        page_count=result.page_count,
        extraction_method=result.extraction_method,
        extracted_text_preview=result.extracted_text_preview,
        structured=result.structured,
    )
