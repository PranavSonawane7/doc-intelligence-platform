"""
Document Processing Task

Main task for processing uploaded documents:
1. Parse document content
2. Chunk text
3. Generate embeddings
4. Run classification
5. Detect anomalies
6. Update database
"""

import asyncio
from datetime import datetime, timedelta
from typing import Optional

from celery import shared_task
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from workers.celery_app import celery_app
from app.config import get_settings
from app.services.storage import StorageService
from app.services.database import async_session_maker
from app.models.document import Document, DocumentChunk, DocumentStatus
from etl.pipeline import DocumentProcessor
from ml.embeddings.generator import EmbeddingGenerator
from ml.embeddings.faiss_store import FAISSVectorStore
from ml.document_classifier.inference import ClassificationService
from ml.anomaly_detector.inference import AnomalyDetectionService

settings = get_settings()


@celery_app.task(bind=True, max_retries=3)
def process_document(self, document_id: str):
    """
    Process a document through the complete pipeline.
    
    Steps:
    1. Fetch document from storage
    2. Parse and chunk
    3. Generate embeddings
    4. Store in vector database
    5. Run classification
    6. Detect anomalies
    7. Update document status
    """
    try:
        # Run async function in sync context
        asyncio.run(_process_document_async(document_id))
    except Exception as e:
        # Update status to failed
        asyncio.run(_update_document_status(
            document_id, 
            DocumentStatus.FAILED,
            error_message=str(e)
        ))
        raise self.retry(exc=e, countdown=60)


async def _process_document_async(document_id: str):
    """Async document processing."""
    async with async_session_maker() as session:
        # Get document
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()
        
        if not document:
            raise ValueError(f"Document not found: {document_id}")
        
        # Update status to processing
        document.status = DocumentStatus.PROCESSING
        await session.commit()
        
        # Get file content from storage
        storage = StorageService()
        content = await storage.get_file(document.storage_path)
        
        # Initialize processors
        processor = DocumentProcessor()
        embedding_generator = EmbeddingGenerator()
        vector_store = FAISSVectorStore()
        classification_service = ClassificationService()
        anomaly_service = AnomalyDetectionService()
        
        # Step 1: Parse and chunk document
        processed = await processor.process(
            content=content,
            filename=document.filename,
            document_id=document_id
        )
        
        # Update document stats
        document.word_count = processed.word_count
        document.chunk_count = processed.chunk_count
        document.content_hash = storage.compute_hash(content)
        
        # Step 2: Generate embeddings for chunks
        chunk_texts = [chunk.content for chunk in processed.chunks]
        chunk_ids = [f"{document_id}_{chunk.chunk_index}" for chunk in processed.chunks]
        
        if chunk_texts:
            embeddings_result = await embedding_generator.generate_embeddings(
                texts=chunk_texts,
                chunk_ids=chunk_ids
            )
            
            # Step 3: Store in vector database
            embeddings = [r.embedding for r in embeddings_result]
            
            vector_store.add(
                embeddings=embeddings,
                chunk_ids=chunk_ids,
                document_ids=[document_id] * len(embeddings),
                contents=chunk_texts,
                metadata_list=[{
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index
                } for chunk in processed.chunks]
            )
            vector_store.save()
            
            # Store chunks in database
            for chunk, embedding_result in zip(processed.chunks, embeddings_result):
                db_chunk = DocumentChunk(
                    id=f"{document_id}_{chunk.chunk_index}",
                    document_id=document_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    page_number=chunk.page_number,
                    embedding_id=embedding_result.chunk_id
                )
                session.add(db_chunk)
        
        # Step 4: Run classification
        classification = await classification_service.classify_text(
            text=processed.full_text[:10000],  # Limit text length
            document_id=document_id
        )
        
        document.classification = classification.predicted_class
        document.classification_confidence = classification.confidence
        
        # Step 5: Detect anomalies
        anomaly_result = await anomaly_service.detect_anomalies(
            text=processed.full_text[:10000],
            document_id=document_id
        )
        
        document.is_anomaly = 1 if anomaly_result.is_anomaly else 0
        document.anomaly_score = anomaly_result.overall_score
        
        # Update status to completed
        document.status = DocumentStatus.COMPLETED
        document.processed_at = datetime.utcnow()
        
        await session.commit()


async def _update_document_status(
    document_id: str,
    status: DocumentStatus,
    error_message: Optional[str] = None
):
    """Update document status in database."""
    async with async_session_maker() as session:
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                status=status,
                error_message=error_message,
                updated_at=datetime.utcnow()
            )
        )
        await session.commit()


@celery_app.task
def retry_failed_documents():
    """Retry processing failed documents."""
    asyncio.run(_retry_failed_documents_async())


async def _retry_failed_documents_async():
    """Async retry failed documents."""
    async with async_session_maker() as session:
        # Get failed documents from last 24 hours
        cutoff = datetime.utcnow() - timedelta(hours=24)
        
        result = await session.execute(
            select(Document)
            .where(Document.status == DocumentStatus.FAILED)
            .where(Document.updated_at > cutoff)
        )
        
        documents = result.scalars().all()
        
        for doc in documents:
            # Queue for reprocessing
            process_document.delay(doc.id)


@celery_app.task
def cleanup_old_results():
    """Clean up old processing results and temporary files."""
    # Implementation depends on cleanup requirements
    pass
