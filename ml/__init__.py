"""
ML Module - Machine Learning Components

This module provides:
- Document classifier (BERT + sklearn)
- Anomaly detector (Isolation Forest)
- Embedding generator and FAISS vector store
"""

from ml.embeddings.generator import EmbeddingGenerator
from ml.embeddings.faiss_store import FAISSVectorStore

__all__ = [
    "EmbeddingGenerator",
    "FAISSVectorStore"
]
