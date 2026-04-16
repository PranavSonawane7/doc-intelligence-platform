"""
Classification Inference Service

Provides high-level classification API:
- Load model
- Generate embeddings
- Run classification
- Return structured results
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass

import numpy as np

from ml.document_classifier.model import DocumentClassifier, ClassificationPrediction
from ml.embeddings.generator import EmbeddingGenerator
from app.config import get_settings

settings = get_settings()


@dataclass
class ClassificationResult:
    """Complete classification result."""
    document_id: str
    predicted_class: str
    confidence: float
    all_scores: Dict[str, float]
    model_version: str


class ClassificationService:
    """
    High-level classification service.
    
    Combines embedding generation and classification
    into a single interface.
    """
    
    def __init__(
        self,
        use_local_embeddings: bool = False
    ):
        """
        Initialize classification service.
        
        Args:
            use_local_embeddings: Use local model for embeddings
        """
        self.embedding_generator = EmbeddingGenerator(use_local=use_local_embeddings)
        self.classifier = DocumentClassifier(
            embedding_dim=self.embedding_generator.dimension
        )
    
    async def classify_text(
        self,
        text: str,
        document_id: str
    ) -> ClassificationResult:
        """
        Classify a document from its text.
        
        Args:
            text: Document text content
            document_id: Document identifier
            
        Returns:
            ClassificationResult
        """
        # Generate embedding
        embedding_result = await self.embedding_generator.generate_embedding(text)
        
        # Run classification
        prediction = self.classifier.predict(embedding_result.embedding)
        
        return ClassificationResult(
            document_id=document_id,
            predicted_class=prediction.predicted_class,
            confidence=prediction.confidence,
            all_scores=prediction.all_probabilities,
            model_version=self.classifier.VERSION
        )
    
    async def classify_embedding(
        self,
        embedding: np.ndarray,
        document_id: str
    ) -> ClassificationResult:
        """
        Classify a document from its embedding.
        
        Args:
            embedding: Pre-computed embedding
            document_id: Document identifier
            
        Returns:
            ClassificationResult
        """
        prediction = self.classifier.predict(embedding)
        
        return ClassificationResult(
            document_id=document_id,
            predicted_class=prediction.predicted_class,
            confidence=prediction.confidence,
            all_scores=prediction.all_probabilities,
            model_version=self.classifier.VERSION
        )
    
    def get_categories(self) -> list:
        """Get list of classification categories."""
        return self.classifier.categories
    
    @property
    def is_ready(self) -> bool:
        """Check if service is ready (model loaded)."""
        return self.classifier.is_trained
