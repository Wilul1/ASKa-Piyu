"""ChromaDB persistence for the institutional knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


@dataclass
class RetrievedChunk:
    document_id: str
    title: str
    source_filename: str
    chunk_index: int
    text: str
    relevance_score: float


class KnowledgeBaseStore:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def chunk_count(self) -> int:
        return self._collection.count()

    def add_document_chunks(
        self,
        *,
        document_id: str,
        title: str,
        source_filename: str,
        document_type: str,
        chunks: list,
    ) -> int:
        if not chunks:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            chunk_id = f"{document_id}::{chunk.chunk_index}"
            ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append(
                {
                    "document_id": document_id,
                    "title": title,
                    "source_filename": source_filename,
                    "document_type": document_type,
                    "chunk_index": chunk.chunk_index,
                    "char_start": chunk.char_start,
                }
            )

        self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        existing = self._collection.get(where={"document_id": document_id})
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or settings.rag_top_k
        if self._collection.count() == 0:
            return []

        result = self._collection.query(
            query_texts=[query.strip()],
            n_results=min(k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        docs = result.get("documents") or [[]]
        metas = result.get("metadatas") or [[]]
        distances = result.get("distances") or [[]]

        for text, meta, distance in zip(docs[0], metas[0], distances[0]):
            if not text or not meta:
                continue
            # Chroma cosine distance: lower = more similar; convert to 0–1 relevance
            relevance = max(0.0, 1.0 - float(distance))
            chunks.append(
                RetrievedChunk(
                    document_id=str(meta.get("document_id", "")),
                    title=str(meta.get("title", "")),
                    source_filename=str(meta.get("source_filename", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    relevance_score=round(relevance, 4),
                )
            )
        return chunks


@lru_cache(maxsize=1)
def get_knowledge_base_store() -> KnowledgeBaseStore:
    return KnowledgeBaseStore()
