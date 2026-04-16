"""
Insight Models

Pydantic schemas for classification, anomaly detection, and analytics.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field, ConfigDict

from app.models.document import DocumentStatus


class ClassificationResult(BaseModel):
    """Schema for document classification results."""
    document_id: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    all_scores: Dict[str, float] = Field(default_factory=dict)
    model_version: str


class AnomalyDetail(BaseModel):
    """Schema for individual anomaly details."""
    type: str
    description: str
    severity: str = Field(..., pattern="^(low|medium|high|critical)$")
    location: Optional[str] = None
    value: Optional[Any] = None


class AnomalyResult(BaseModel):
    """Schema for anomaly detection results."""
    document_id: str
    is_anomaly: bool
    anomaly_score: float = Field(ge=-1.0, le=1.0)
    anomalies: List[AnomalyDetail] = []
    model_version: str


class EntityMention(BaseModel):
    """Schema for named entity."""
    text: str
    type: str
    count: int = 1


class TopicScore(BaseModel):
    """Schema for topic with score."""
    topic: str
    score: float


class DocumentInsights(BaseModel):
    """Combined insights for a document."""
    document_id: str
    filename: str
    file_type: str
    status: DocumentStatus
    
    # Classification
    classification: Optional[ClassificationResult] = None
    
    # Anomaly
    anomaly: Optional[AnomalyResult] = None
    
    # Statistics
    word_count: int = 0
    chunk_count: int = 0
    
    # Extracted information
    entities: List[EntityMention] = []
    topics: List[TopicScore] = []
    
    # Timestamps
    processed_at: Optional[datetime] = None


class SystemStats(BaseModel):
    """System-wide statistics."""
    total_documents: int
    documents_by_status: Dict[str, int]
    documents_by_type: Dict[str, int]
    total_queries: int
    anomalies_detected: int
    last_updated: datetime


class ProcessingMetrics(BaseModel):
    """Metrics for document processing."""
    total_processed: int
    average_processing_time_ms: float
    success_rate: float
    documents_per_hour: float
    
    # By type
    metrics_by_type: Dict[str, Dict[str, Any]] = {}
