from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import StructuredDocumentSchema
from app.services.admin.knowledge_base_pipeline import KnowledgeBaseIngestResult
from app.services.chroma_store import RetrievedChunk
from app.services.student.question_service import QuestionAnswerResult

client = TestClient(app)
ADMIN_HEADERS = {"X-Admin-Key": "test-admin-key"}


def test_health():
    with patch("app.services.chroma_store.get_knowledge_base_store") as mock_get:
        mock_get.return_value.chunk_count = 3
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "admin" in data["flows"]
    assert "student" in data["flows"]


@patch("app.routes.admin.knowledge_base.settings.admin_api_key", "test-admin-key")
@patch("app.routes.admin.knowledge_base.extract_document_preview")
def test_admin_extract(mock_extract):
    mock_extract.return_value = {
        "document_type": "pdf",
        "extracted_text": "Service:\n  LSPU Entrance Test",
        "page_count": 2,
        "extraction_method": "digital",
        "structured": StructuredDocumentSchema(
            fields=[],
            formatted_text="Service:\n  LSPU Entrance Test",
        ),
    }
    response = client.post(
        "/admin/knowledge-base/extract",
        headers=ADMIN_HEADERS,
        files={"file": ("handbook.pdf", b"%PDF", "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["flow"] == "admin_extraction"
    assert data["document_type"] == "pdf"


@patch("app.routes.admin.knowledge_base.settings.admin_api_key", "test-admin-key")
@patch("app.routes.admin.knowledge_base.ingest_document_into_knowledge_base")
def test_admin_ingest(mock_ingest):
    mock_ingest.return_value = KnowledgeBaseIngestResult(
        document_id="doc-1",
        document_type="pdf",
        source_filename="handbook.pdf",
        title="Student Handbook",
        chunks_indexed=12,
        page_count=40,
        extraction_method="digital",
        extracted_text_preview="Service:\n  LSPU Entrance Test",
        structured=StructuredDocumentSchema(
            fields=[],
            formatted_text="Service:\n  LSPU Entrance Test",
        ),
    )
    response = client.post(
        "/admin/knowledge-base/ingest",
        headers=ADMIN_HEADERS,
        files={"file": ("handbook.pdf", b"%PDF", "application/pdf")},
        data={"title": "Student Handbook"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["flow"] == "admin_knowledge_base_ingest"
    assert data["chunks_indexed"] == 12


@patch("app.routes.admin.knowledge_base.settings.admin_api_key", None)
def test_admin_extract_requires_key():
    response = client.post(
        "/admin/knowledge-base/extract",
        files={"file": ("handbook.pdf", b"%PDF", "application/pdf")},
    )
    assert response.status_code == 503


@patch("app.routes.student.chat.answer_student_question")
def test_student_ask(mock_answer):
    mock_answer.return_value = QuestionAnswerResult(
        question="How do I enroll?",
        answer="Based on official documents, enrollment requires...",
        sources=[
            RetrievedChunk(
                document_id="doc-1",
                title="Handbook",
                source_filename="handbook.pdf",
                chunk_index=0,
                text="Enrollment steps...",
                relevance_score=0.91,
            )
        ],
    )
    response = client.post(
        "/student/ask",
        json={"question": "How do I enroll?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["flow"] == "student_question"
    assert data["answer"]
    assert len(data["sources"]) == 1


@patch("app.routes.student.chat.answer_student_question")
def test_student_ask_empty_kb(mock_answer):
    from app.services.student.question_service import EmptyKnowledgeBaseError

    mock_answer.side_effect = EmptyKnowledgeBaseError("Knowledge base is empty.")
    response = client.post("/student/ask", json={"question": "Hello?"})
    assert response.status_code == 503
