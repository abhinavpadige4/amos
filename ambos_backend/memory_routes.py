"""AMOS Stage 6 — Memory & RAG API Endpoints

Endpoints for memory CRUD, search, document ingestion, and stats.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ambos_backend.memory_manager import (
    MemoryCategory,
    get_embedding_provider,
    get_memory_repository,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/memory", tags=["memory"])


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class MemoryCreateRequest(BaseModel):
    memory_type: str = Field(
        ..., description="working | episodic | semantic | procedural"
    )
    content: str = Field(..., description="Memory content")
    source_task_id: str | None = Field(None, description="Source task ID")
    project_id: str | None = Field(None, description="Project/workspace ID")
    metadata: dict[str, Any] | None = Field(None, description="Extra metadata")


class MemoryUpdateRequest(BaseModel):
    content: str | None = Field(None, description="New content")
    metadata: dict[str, Any] | None = Field(None, description="Metadata to merge")


class MemoryResponse(BaseModel):
    memory_id: str
    memory_type: str
    content: str
    source_task_id: str | None
    project_id: str | None
    metadata: dict[str, Any]
    embedding_ref: str | None
    created_at: str
    updated_at: str


class MemoryListResponse(BaseModel):
    memories: list[MemoryResponse]
    total: int


class MemorySearchRequest(BaseModel):
    query: str = Field(..., description="Search query")
    project_id: str | None = Field(None, description="Filter by project")
    memory_type: str | None = Field(None, description="Filter by category")
    top_k: int = Field(5, ge=1, le=20, description="Max results")
    use_semantic: bool = Field(True, description="Use semantic search")


class MemorySearchResult(BaseModel):
    memory_id: str
    memory_type: str
    content: str
    source_task_id: str | None
    project_id: str | None
    metadata: dict[str, Any]
    relevance_score: float
    created_at: str


class MemoryStatsResponse(BaseModel):
    total_memories: int
    by_type: dict[str, int]
    total_chunks: int
    total_documents: int
    embedding_provider: bool
    embedding_dimension: int


class DocumentIngestRequest(BaseModel):
    filename: str = Field(..., description="Document filename")
    content: str = Field(..., description="Document text content")
    project_id: str | None = Field(None, description="Project ID")
    metadata: dict[str, Any] | None = Field(None, description="Extra metadata")


class DocumentIngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
async def create_memory(request: MemoryCreateRequest):
    """Create a new memory record."""
    if request.memory_type not in MemoryCategory.ALL:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid memory_type. Must be one of: {', '.join(MemoryCategory.ALL)}",
        )

    repo = get_memory_repository()
    record = repo.create(
        memory_type=request.memory_type,
        content=request.content,
        source_task_id=request.source_task_id,
        project_id=request.project_id,
        metadata=request.metadata,
    )
    return record.to_dict()


@router.get("/stats", response_model=MemoryStatsResponse)
async def memory_stats():
    """Get memory statistics."""
    repo = get_memory_repository()
    stats = repo.stats()
    return stats


@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(memory_id: str):
    """Get a memory by ID."""
    repo = get_memory_repository()
    record = repo.get(memory_id)
    if not record:
        raise HTTPException(status_code=404, detail="Memory not found")
    return record.to_dict()


@router.put("/{memory_id}", response_model=MemoryResponse)
async def update_memory(memory_id: str, request: MemoryUpdateRequest):
    """Update a memory's content and/or metadata."""
    repo = get_memory_repository()
    existing = repo.get(memory_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Memory not found")

    ok = repo.update(
        memory_id=memory_id,
        content=request.content,
        metadata=request.metadata,
        regenerate_embedding=request.content is not None,
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Update failed")

    return repo.get(memory_id).to_dict()


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(memory_id: str):
    """Delete a memory by ID."""
    repo = get_memory_repository()
    if not repo.get(memory_id):
        raise HTTPException(status_code=404, detail="Memory not found")
    repo.delete(memory_id)
    return JSONResponse(status_code=204, content=None)


@router.get("", response_model=MemoryListResponse)
async def list_memories(
    memory_type: str | None = None,
    project_id: str | None = None,
    source_task_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """List memories with optional filters."""
    repo = get_memory_repository()
    records = repo.list(
        memory_type=memory_type,
        project_id=project_id,
        source_task_id=source_task_id,
        limit=limit,
        offset=offset,
    )
    return {
        "memories": [r.to_dict() for r in records],
        "total": len(records),
    }


@router.post("/search", response_model=list[MemorySearchResult])
async def search_memories(request: MemorySearchRequest):
    """Search memories using semantic or keyword search."""
    repo = get_memory_repository()
    results = repo.search(
        query=request.query,
        project_id=request.project_id,
        memory_type=request.memory_type,
        top_k=request.top_k,
        use_semantic=request.use_semantic,
    )
    return [
        {
            "memory_id": record.memory_id,
            "memory_type": record.memory_type,
            "content": record.content,
            "source_task_id": record.source_task_id,
            "project_id": record.project_id,
            "metadata": record.metadata,
            "relevance_score": score,
            "created_at": record.created_at,
        }
        for record, score in results
    ]


@router.post("/documents/ingest", response_model=DocumentIngestResponse)
async def ingest_document(request: DocumentIngestRequest):
    """Ingest a text document into the knowledge base."""
    repo = get_memory_repository()
    doc_id = repo.ingest_document(
        filename=request.filename,
        file_path=f"ingested/{request.filename}",
        content=request.content,
        project_id=request.project_id,
        metadata=request.metadata,
    )
    # Count chunks
    chunks = repo.search(
        query="",  # dummy - we just need count
        project_id=request.project_id,
        top_k=1000,
        use_semantic=False,
    )
    # Actually we know chunk count from ingestion
    return {
        "doc_id": doc_id,
        "filename": request.filename,
        "chunk_count": len(request.content) // 400 + 1,  # rough estimate
    }


@router.post("/documents/ingest-file")
async def ingest_document_file(
    project_id: str | None = None,
    file: UploadFile = File(...),
):
    """Ingest an uploaded document file into the knowledge base."""
    content_bytes = await file.read()
    try:
        content = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        content = content_bytes.decode("utf-8", errors="replace")

    repo = get_memory_repository()
    doc_id = repo.ingest_document(
        filename=file.filename or "uploaded",
        file_path=f"ingested/{file.filename}",
        content=content,
        project_id=project_id,
        metadata={"uploaded": True},
    )

    return {
        "doc_id": doc_id,
        "filename": file.filename or "uploaded",
        "chunk_count": len(content) // 400 + 1,
    }


@router.get("/embedding-provider")
async def embedding_provider_info():
    """Get embedding provider information."""
    provider = get_embedding_provider()
    return {
        "available": provider.available,
        "dimension": provider.dimension,
        "type": "sentence-transformers" if provider._model is not None else "hash-fallback",
    }
