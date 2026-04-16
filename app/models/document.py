"""
Document Models

SQLAlchemy ORM model and Pydantic schemas for documents.
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List

from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import Column, String, Integer, DateTime, Text, Float, Enum as SQLEnum
from sqlalchemy.dialects.postgresql import ARRAY

from app.services.database import Base


class DocumentStatus(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Document(Base):
    """SQLAlchemy model for documents."""
    
    __tablename__ = "documents"
    
    id = Column(String(36), primary_key=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(20), nullable=False)
    file_size = Column(Integer, nullable=False)
    storage_path = Column(String(500), nullable=False)
    status = Column(SQLEnum(DocumentStatus), default=DocumentStatus.PENDING)
    
    # Processing results
    content_hash = Column(String(64), nullable=True)
    word_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=True)
    
    # Classification
    classification = Column(String(50), nullable=True)
    classification_confidence = Column(Float, nullable=True)
    
    # Anomaly detection
    is_anomaly = Column(Integer, default=0)
    anomaly_score = Column(Float, nullable=True)
    
    # Metadata
    summary = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class DocumentCreate(BaseModel):
    """Schema for creating a document (used internally)."""
    filename: str
    file_type: str
    file_size: int
    storage_path: str


class DocumentResponse(BaseModel):
    """Schema for document API responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    filename: str
    file_type: str
    file_size: int
    status: DocumentStatus
    
    # Processing results
    word_count: Optional[int] = None
    chunk_count: Optional[int] = None
    classification: Optional[str] = None
    classification_confidence: Optional[float] = None
    is_anomaly: Optional[bool] = None
    anomaly_score: Optional[float] = None
    summary: Optional[str] = None
    
    # Timestamps
    created_at: datetime
    processed_at: Optional[datetime] = None
    
    # Error info
    error_message: Optional[str] = None


class DocumentChunk(Base):
    """SQLAlchemy model for document chunks (for RAG)."""
    
    __tablename__ = "document_chunks"
    
    id = Column(String(36), primary_key=True)
    document_id = Column(String(36), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    
    # Metadata
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    page_number = Column(Integer, nullable=True)
    
    # Embedding reference (stored in FAISS, ID stored here)
    embedding_id = Column(String(36), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class ChunkResponse(BaseModel):
    """Schema for chunk API responses."""
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    document_id: str
    chunk_index: int
    content: str
    page_number: Optional[int] = None
