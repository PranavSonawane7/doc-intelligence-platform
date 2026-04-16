"""
Query Models

Pydantic schemas and SQLAlchemy models for Q&A functionality.
"""

from datetime import datetime
from typing import Optional, List

from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import Column, String, DateTime, Text, Float, Integer, JSON

from app.services.database import Base


class QueryHistory(Base):
    """SQLAlchemy model for query history."""
    
    __tablename__ = "query_history"
    
    id = Column(String(36), primary_key=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=True)
    
    # Search context
    document_ids = Column(JSON, nullable=True)
    retrieved_chunks = Column(JSON, nullable=True)
    
    # Metrics
    confidence = Column(Float, nullable=True)
    processing_time_ms = Column(Integer, nullable=True)
    
    # Feedback
    user_rating = Column(Integer, nullable=True)
    user_feedback = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class QueryRequest(BaseModel):
    """Schema for Q&A request."""
    question: str = Field(..., min_length=3, max_length=1000, description="The question to ask")
    document_ids: Optional[List[str]] = Field(None, description="Limit search to specific documents")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    include_sources: bool = Field(True, description="Include source citations in response")


class SourceCitation(BaseModel):
    """Schema for source citation in answers."""
    document_id: str
    document_name: str
    chunk_id: str
    content_preview: str = Field(..., max_length=500)
    page_number: Optional[int] = None
    relevance_score: float


class QueryResponse(BaseModel):
    """Schema for Q&A response."""
    model_config = ConfigDict(from_attributes=True)
    
    query_id: str
    question: str
    answer: str
    sources: List[SourceCitation] = []
    confidence: float = Field(ge=0.0, le=1.0)
    processing_time_ms: int


class ConversationMessage(BaseModel):
    """Schema for conversation history."""
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ConversationRequest(BaseModel):
    """Schema for conversational Q&A with history."""
    messages: List[ConversationMessage]
    document_ids: Optional[List[str]] = None
    top_k: int = Field(5, ge=1, le=20)
