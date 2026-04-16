"""
Document Management Endpoints

Provides endpoints for:
- Uploading documents (PDF, Word, CSV, TXT, Log)
- Listing documents
- Getting document details
- Deleting documents
- Triggering document processing
"""

import os
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.models.document import Document, DocumentCreate, DocumentResponse, DocumentStatus
from app.services.storage import StorageService
from app.config import get_settings

router = APIRouter()
settings = get_settings()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".csv", ".xlsx", ".txt", ".log"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


def get_storage_service() -> StorageService:
    """Get storage service instance."""
    return StorageService()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    storage: StorageService = Depends(get_storage_service)
):
    """
    Upload a document for processing.
    
    Supported formats: PDF, Word (docx), CSV, Excel (xlsx), TXT, Log files
    
    The document will be:
    1. Validated and saved to storage
    2. Queued for async processing (parsing, embedding, classification)
    """
    # Validate file extension
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    # Generate unique document ID
    doc_id = str(uuid.uuid4())
    
    # Save to storage
    storage_path = await storage.save_file(
        content=content,
        filename=file.filename,
        doc_id=doc_id
    )
    
    # Create database record
    document = Document(
        id=doc_id,
        filename=file.filename,
        file_type=file_ext.lstrip("."),
        file_size=len(content),
        storage_path=storage_path,
        status=DocumentStatus.PENDING,
        created_at=datetime.utcnow()
    )
    
    db.add(document)
    await db.commit()
    await db.refresh(document)
    
    # TODO: Trigger async processing task
    # from workers.tasks.process_document import process_document
    # process_document.delay(doc_id)
    
    return DocumentResponse.model_validate(document)


@router.get("/", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[DocumentStatus] = None,
    file_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """
    List all uploaded documents with pagination.
    
    Optional filters:
    - status: Filter by processing status
    - file_type: Filter by file type (pdf, docx, csv, etc.)
    """
    query = select(Document).order_by(Document.created_at.desc())
    
    if status:
        query = query.where(Document.status == status)
    if file_type:
        query = query.where(Document.file_type == file_type)
    
    query = query.offset(skip).limit(limit)
    result = await db.execute(query)
    documents = result.scalars().all()
    
    return [DocumentResponse.model_validate(doc) for doc in documents]


@router.get("/count")
async def get_document_count(
    status: Optional[DocumentStatus] = None,
    db: AsyncSession = Depends(get_db)
):
    """Get total document count, optionally filtered by status."""
    query = select(func.count(Document.id))
    if status:
        query = query.where(Document.status == status)
    
    result = await db.execute(query)
    count = result.scalar()
    
    return {"count": count}


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """Get document details by ID."""
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    storage: StorageService = Depends(get_storage_service)
):
    """
    Delete a document and its associated data.
    
    This will:
    1. Remove the file from storage
    2. Delete embeddings from vector store
    3. Remove database records
    """
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete from storage
    await storage.delete_file(document.storage_path)
    
    # Delete from database
    await db.delete(document)
    await db.commit()
    
    return {"message": "Document deleted successfully", "id": document_id}


@router.post("/{document_id}/reprocess")
async def reprocess_document(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Re-trigger processing for a document.
    Useful if processing failed or you want to update embeddings.
    """
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Update status
    document.status = DocumentStatus.PENDING
    document.processed_at = None
    document.error_message = None
    await db.commit()
    
    # TODO: Trigger async processing task
    # from workers.tasks.process_document import process_document
    # process_document.delay(document_id)
    
    return {"message": "Document queued for reprocessing", "id": document_id}
