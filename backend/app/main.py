from app.utils.console_encoding import configure_console_encoding

configure_console_encoding()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.admin.knowledge_base import router as admin_kb_router
from app.routes.student.chat import router as student_router

app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description="""
ASKa-Piyu has **two separate flows**:

### 1. Admin — Knowledge base creation
`POST /admin/knowledge-base/ingest` — Upload handbook/policy → OCR/PDF extract → clean → chunk → ChromaDB

`POST /admin/knowledge-base/extract` — Preview extraction only (no indexing)

Used at deployment, policy updates, and maintenance.

### 2. Student — Question answering
`POST /student/ask` — Question → ChromaDB search → AI answer

**No OCR. No document upload.** Knowledge must be prepared beforehand.
""",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(admin_kb_router)
app.include_router(student_router)


@app.get("/health")
def health_check() -> dict:
    from app.services.chroma_store import get_knowledge_base_store

    store = get_knowledge_base_store()
    return {
        "status": "ok",
        "service": "aska-piyu",
        "knowledge_base_chunks": store.chunk_count,
        "flows": {
            "admin": "/admin/knowledge-base/ingest",
            "student": "/student/ask",
        },
    }
