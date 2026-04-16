"""
Insights & Analytics Endpoints

Provides:
- Document classification results
- Anomaly detection results
- Analytics and statistics
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.models.document import Document, DocumentStatus
from app.models.insight import (
    ClassificationResult,
    AnomalyResult,
    DocumentInsights,
    SystemStats
)
from app.config import get_settings

router = APIRouter()
settings = get_settings()


@router.get("/classification/{document_id}", response_model=ClassificationResult)
async def get_classification(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get classification results for a document.
    
    Returns:
    - Predicted document category (invoice, report, contract, etc.)
    - Confidence scores for each category
    """
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # TODO: Return actual classification from ML model
    return ClassificationResult(
        document_id=document_id,
        predicted_class=document.classification or "unknown",
        confidence=document.classification_confidence or 0.0,
        all_scores={
            "report": 0.0,
            "invoice": 0.0,
            "contract": 0.0,
            "email": 0.0,
            "other": 1.0
        },
        model_version="1.0.0"
    )


@router.get("/anomalies/{document_id}", response_model=AnomalyResult)
async def get_anomalies(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get anomaly detection results for a document.
    
    Returns:
    - Whether anomalies were detected
    - Anomaly score (-1 to 1, where -1 is most anomalous)
    - Specific anomalies found (if any)
    """
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # TODO: Return actual anomaly detection results
    return AnomalyResult(
        document_id=document_id,
        is_anomaly=False,
        anomaly_score=0.0,
        anomalies=[],
        model_version="1.0.0"
    )


@router.get("/document/{document_id}", response_model=DocumentInsights)
async def get_document_insights(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get all insights for a document.
    
    Combines:
    - Classification results
    - Anomaly detection
    - Document statistics
    - Key entities and topics
    """
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()
    
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return DocumentInsights(
        document_id=document_id,
        filename=document.filename,
        file_type=document.file_type,
        status=document.status,
        classification=ClassificationResult(
            document_id=document_id,
            predicted_class=document.classification or "unknown",
            confidence=document.classification_confidence or 0.0,
            all_scores={},
            model_version="1.0.0"
        ),
        anomaly=AnomalyResult(
            document_id=document_id,
            is_anomaly=False,
            anomaly_score=0.0,
            anomalies=[],
            model_version="1.0.0"
        ),
        word_count=document.word_count or 0,
        chunk_count=document.chunk_count or 0,
        entities=[],
        topics=[],
        processed_at=document.processed_at
    )


@router.get("/stats", response_model=SystemStats)
async def get_system_stats(db: AsyncSession = Depends(get_db)):
    """
    Get system-wide statistics.
    
    Returns:
    - Total documents by status
    - Documents by type
    - Classification distribution
    - Processing metrics
    """
    # Total documents
    total_result = await db.execute(select(func.count(Document.id)))
    total_docs = total_result.scalar() or 0
    
    # Documents by status
    status_counts = {}
    for status in DocumentStatus:
        result = await db.execute(
            select(func.count(Document.id)).where(Document.status == status)
        )
        status_counts[status.value] = result.scalar() or 0
    
    # Documents by type
    type_result = await db.execute(
        select(Document.file_type, func.count(Document.id))
        .group_by(Document.file_type)
    )
    type_counts = {row[0]: row[1] for row in type_result.all()}
    
    return SystemStats(
        total_documents=total_docs,
        documents_by_status=status_counts,
        documents_by_type=type_counts,
        total_queries=0,  # TODO: Count from query history
        anomalies_detected=0,  # TODO: Count anomalous documents
        last_updated=datetime.utcnow()
    )


@router.get("/classifications/summary")
async def get_classification_summary(db: AsyncSession = Depends(get_db)):
    """Get summary of all document classifications."""
    result = await db.execute(
        select(Document.classification, func.count(Document.id))
        .where(Document.classification.isnot(None))
        .group_by(Document.classification)
    )
    
    return {
        "classifications": {
            row[0]: row[1] for row in result.all()
        }
    }


@router.get("/anomalies/summary")
async def get_anomaly_summary(db: AsyncSession = Depends(get_db)):
    """Get summary of anomaly detection results."""
    # TODO: Implement when anomaly detection is ready
    return {
        "total_analyzed": 0,
        "anomalies_found": 0,
        "anomaly_rate": 0.0
    }
