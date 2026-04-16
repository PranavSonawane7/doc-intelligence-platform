"""
Anomaly Detection Task

Runs anomaly detection on documents.
"""

import asyncio
from typing import List
from datetime import datetime

from workers.celery_app import celery_app
from ml.anomaly_detector.inference import AnomalyDetectionService


@celery_app.task(bind=True, max_retries=3)
def detect_anomalies_in_document(
    self,
    document_id: str,
    text: str
):
    """
    Detect anomalies in a single document.
    
    Args:
        document_id: Document identifier
        text: Document text content
    """
    try:
        result = asyncio.run(_detect_anomalies_async(document_id, text))
        return result
    except Exception as e:
        raise self.retry(exc=e, countdown=30)


async def _detect_anomalies_async(document_id: str, text: str) -> dict:
    """Async anomaly detection."""
    service = AnomalyDetectionService()
    
    result = await service.detect_anomalies(
        text=text[:10000],  # Limit text length
        document_id=document_id
    )
    
    # Update database
    from app.services.database import async_session_maker
    from app.models.document import Document
    from sqlalchemy import update
    
    async with async_session_maker() as session:
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                is_anomaly=1 if result.is_anomaly else 0,
                anomaly_score=result.overall_score,
                updated_at=datetime.utcnow()
            )
        )
        await session.commit()
    
    return {
        "document_id": document_id,
        "is_anomaly": result.is_anomaly,
        "anomaly_score": result.overall_score
    }


@celery_app.task
def batch_detect_anomalies(document_ids: List[str]):
    """
    Batch detect anomalies in multiple documents.
    
    Args:
        document_ids: List of document IDs
    """
    results = []
    
    for doc_id in document_ids:
        result = detect_anomalies_in_document.delay(doc_id, "")
        results.append(result.id)
    
    return {
        "tasks_queued": len(results),
        "task_ids": results
    }


@celery_app.task
def train_anomaly_baseline():
    """
    Train anomaly detector on current document corpus.
    
    Should be run after significant corpus changes.
    """
    asyncio.run(_train_baseline_async())


async def _train_baseline_async():
    """Async baseline training."""
    from app.services.database import async_session_maker
    from app.models.document import Document, DocumentChunk, DocumentStatus
    from sqlalchemy import select
    
    service = AnomalyDetectionService()
    
    async with async_session_maker() as session:
        # Get completed documents
        result = await session.execute(
            select(Document)
            .where(Document.status == DocumentStatus.COMPLETED)
            .limit(1000)  # Limit for training
        )
        documents = result.scalars().all()
        
        if not documents:
            return {"status": "no_documents"}
        
        # Prepare training data
        training_data = []
        
        for doc in documents:
            # Get first chunk text
            chunk_result = await session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == doc.id)
                .limit(1)
            )
            chunk = chunk_result.scalar_one_or_none()
            
            if chunk:
                training_data.append({
                    "text": chunk.content,
                    "document_id": doc.id
                })
        
        if training_data:
            metrics = await service.train_baseline(training_data)
            return metrics
        
        return {"status": "no_training_data"}
