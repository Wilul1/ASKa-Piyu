from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str


class DocumentFieldSchema(BaseModel):
    """Dynamic field — any label the parser detects."""

    label: str
    field_type: str = Field(..., description="'text' or 'list'")
    value: str | None = None
    items: list[str] | None = None


class StructuredDocumentSchema(BaseModel):
    fields: list[DocumentFieldSchema]
    formatted_text: str


# --- Admin: knowledge base creation (OCR → ChromaDB) ---


class ExtractDocumentResponse(BaseModel):
    """Preview extraction only; does not update ChromaDB."""

    status: str = "success"
    flow: str = "admin_extraction"
    document_type: str
    extracted_text: str = Field(..., description="Formatted clean text for indexing")
    page_count: int
    structured: StructuredDocumentSchema


class IngestKnowledgeBaseResponse(BaseModel):
    """Full admin pipeline: extract → clean → chunk → embed → ChromaDB."""

    status: str = "success"
    flow: str = "admin_knowledge_base_ingest"
    document_id: str
    document_type: str
    source_filename: str
    title: str
    chunks_indexed: int
    page_count: int
    extraction_method: str
    extracted_text_preview: str
    structured: StructuredDocumentSchema


# --- Student: question answering (ChromaDB search only) ---


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class SourceChunk(BaseModel):
    document_id: str
    title: str
    source_filename: str
    chunk_index: int
    snippet: str
    relevance_score: float


class AskQuestionResponse(BaseModel):
    status: str = "success"
    flow: str = "student_question"
    question: str
    answer: str
    sources: list[SourceChunk]
