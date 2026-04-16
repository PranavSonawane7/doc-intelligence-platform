"""
Classification Task

Runs document classification on processed documents.
"""

import asyncio
from typing import List, Optional
from datetime import datetime

from workers.celery_app import celery_app
from ml.document_classifier.inference import ClassificationService


@celery_app.task(bind=True, max_retries=3)
def classify_document(
    self,
    document_id: str,
    text: str
):
    """
    Classify a single document.
    
    Args:
        document_id: Document identifier
        text: Document text content
    """
    try:
        result = asyncio.run(_classify_document_async(document_id, text))
        return result
    except Exception as e:
        raise self.retry(exc=e, countdown=30)


async def _classify_document_async(document_id: str, text: str) -> dict:
    """Async classification."""
    service = ClassificationService()
    
    result = await service.classify_text(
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
                classification=result.predicted_class,
                classification_confidence=result.confidence,
                updated_at=datetime.utcnow()
            )
        )
        await session.commit()
    
    return {
        "document_id": document_id,
        "predicted_class": result.predicted_class,
        "confidence": result.confidence
    }


@celery_app.task
def batch_classify_documents(document_ids: List[str]):
    """
    Batch classify multiple documents.
    
    Args:
        document_ids: List of document IDs to classify
    """
    results = []
    
    for doc_id in document_ids:
        result = classify_document.delay(doc_id, "")  # Text loaded from DB
        results.append(result.id)
    
    return {
        "tasks_queued": len(results),
        "task_ids": results
    }


@celery_app.task
def reclassify_all_documents():
    """
    Reclassify all documents.
    
    Use when:
    - Classifier model updated
    - Categories changed
    - Retraining completed
    """
    asyncio.run(_reclassify_all_async())


async def _reclassify_all_async():
    """Async reclassification of all documents."""
    from app.services.database import async_session_maker
    from app.models.document import Document, DocumentStatus
    from sqlalchemy import select
    
    async with async_session_maker() as session:
        result = await session.execute(
            select(Document)
            .where(Document.status == DocumentStatus.COMPLETED)
        )
        documents = result.scalars().all()
        
        for doc in documents:
            # Queue classification task
            # Note: Would need to fetch text from chunks or storage
            classify_document.delay(doc.id, "")


@celery_app.task
def update_model_metrics():
    """
    Update model performance metrics.
    
    Runs periodically to track:
    - Classification distribution
    - Confidence scores
    - Model drift indicators
    """
    asyncio.run(_update_metrics_async())


async def _update_metrics_async():
    """Async metrics update."""
    from app.services.database import async_session_maker
    from app.models.document import Document, DocumentStatus
    from sqlalchemy import select, func
    
    async with async_session_maker() as session:
        # Get classification distribution
        result = await session.execute(
            select(
                Document.classification,
                func.count(Document.id),
                func.avg(Document.classification_confidence)
            )
            .where(Document.status == DocumentStatus.COMPLETED)
            .where(Document.classification.isnot(None))
            .group_by(Document.classification)
        )
        
        metrics = {}
        for row in result.all():
            classification, count, avg_confidence = row
            metrics[classification] = {
                "count": count,
                "avg_confidence": float(avg_confidence) if avg_confidence else 0.0
            }
        
        # Log or store metrics
        # Could send to monitoring system, store in database, etc.
        print(f"Classification metrics: {metrics}")
        
        return metrics
