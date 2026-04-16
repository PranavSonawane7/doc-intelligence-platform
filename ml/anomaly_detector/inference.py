"""
Anomaly Detection Service

High-level service for detecting anomalies in documents:
- Content-based anomalies (via embeddings)
- Statistical anomalies (text features)
- Structured data anomalies (CSV/logs)
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.anomaly_detector.model import AnomalyDetector, TextAnomalyFeatures, AnomalyPrediction
from ml.embeddings.generator import EmbeddingGenerator
from app.config import get_settings

settings = get_settings()


@dataclass
class AnomalyReport:
    """Complete anomaly detection report."""
    document_id: str
    is_anomaly: bool
    overall_score: float
    content_anomaly: Optional[AnomalyPrediction]
    statistical_anomaly: Optional[AnomalyPrediction]
    data_anomalies: List[Dict[str, Any]]
    model_version: str


class AnomalyDetectionService:
    """
    High-level anomaly detection service.
    
    Combines multiple detection methods:
    1. Content-based (embedding similarity)
    2. Statistical (text features)
    3. Data-based (for structured data)
    """
    
    def __init__(
        self,
        use_local_embeddings: bool = False
    ):
        """Initialize anomaly detection service."""
        self.embedding_generator = EmbeddingGenerator(use_local=use_local_embeddings)
        self.content_detector = AnomalyDetector(
            model_path=str(settings.model_storage_path) + "/anomaly_content",
            contamination=0.1
        )
        self.statistical_detector = AnomalyDetector(
            model_path=str(settings.model_storage_path) + "/anomaly_stats",
            contamination=0.1
        )
    
    async def detect_anomalies(
        self,
        text: str,
        document_id: str,
        include_content: bool = True,
        include_statistical: bool = True
    ) -> AnomalyReport:
        """
        Detect anomalies in a document.
        
        Args:
            text: Document text content
            document_id: Document identifier
            include_content: Run content-based detection
            include_statistical: Run statistical detection
            
        Returns:
            AnomalyReport with all findings
        """
        content_result = None
        statistical_result = None
        
        # Content-based detection (using embeddings)
        if include_content and self.content_detector.is_trained:
            embedding_result = await self.embedding_generator.generate_embedding(text)
            content_result = self.content_detector.predict(embedding_result.embedding)
        
        # Statistical detection (using text features)
        if include_statistical and self.statistical_detector.is_trained:
            features, _ = TextAnomalyFeatures.extract(text)
            statistical_result = self.statistical_detector.predict(features)
        
        # Calculate overall score
        scores = []
        if content_result:
            scores.append(content_result.anomaly_score)
        if statistical_result:
            scores.append(statistical_result.anomaly_score)
        
        overall_score = np.mean(scores) if scores else 0.0
        is_anomaly = any([
            content_result and content_result.is_anomaly,
            statistical_result and statistical_result.is_anomaly
        ])
        
        return AnomalyReport(
            document_id=document_id,
            is_anomaly=is_anomaly,
            overall_score=float(overall_score),
            content_anomaly=content_result,
            statistical_anomaly=statistical_result,
            data_anomalies=[],
            model_version=AnomalyDetector.VERSION
        )
    
    async def detect_data_anomalies(
        self,
        df: pd.DataFrame,
        document_id: str
    ) -> AnomalyReport:
        """
        Detect anomalies in structured data (DataFrame).
        
        For CSV/Excel files with numeric data.
        
        Args:
            df: Pandas DataFrame with data
            document_id: Document identifier
            
        Returns:
            AnomalyReport for structured data
        """
        data_anomalies = []
        
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            return AnomalyReport(
                document_id=document_id,
                is_anomaly=False,
                overall_score=0.0,
                content_anomaly=None,
                statistical_anomaly=None,
                data_anomalies=[],
                model_version=AnomalyDetector.VERSION
            )
        
        # Train detector on this data
        features = df[numeric_cols].fillna(0).values
        
        if len(features) < 10:
            # Not enough data for meaningful detection
            return AnomalyReport(
                document_id=document_id,
                is_anomaly=False,
                overall_score=0.0,
                content_anomaly=None,
                statistical_anomaly=None,
                data_anomalies=[{"message": "Insufficient data for anomaly detection"}],
                model_version=AnomalyDetector.VERSION
            )
        
        # Create temporary detector for this data
        detector = AnomalyDetector(contamination=0.05, n_estimators=50)
        detector.fit(features, feature_names=numeric_cols)
        
        # Detect anomalies
        predictions = detector.predict_batch(features)
        
        # Collect anomalous rows
        for i, pred in enumerate(predictions):
            if pred.is_anomaly:
                data_anomalies.append({
                    "row_index": i,
                    "anomaly_score": pred.anomaly_score,
                    "details": pred.anomaly_details,
                    "row_data": df.iloc[i].to_dict()
                })
        
        is_anomaly = len(data_anomalies) > 0
        anomaly_rate = len(data_anomalies) / len(df) if len(df) > 0 else 0
        
        return AnomalyReport(
            document_id=document_id,
            is_anomaly=is_anomaly,
            overall_score=float(-anomaly_rate),  # More anomalies = lower score
            content_anomaly=None,
            statistical_anomaly=None,
            data_anomalies=data_anomalies[:100],  # Limit to top 100
            model_version=AnomalyDetector.VERSION
        )
    
    async def train_baseline(
        self,
        documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Train anomaly detectors on a baseline set of documents.
        
        Args:
            documents: List of {'text': ..., 'document_id': ...}
            
        Returns:
            Training metrics
        """
        # Collect features
        embeddings = []
        text_features = []
        
        for doc in documents:
            text = doc['text']
            
            # Generate embedding
            result = await self.embedding_generator.generate_embedding(text)
            embeddings.append(result.embedding)
            
            # Extract text features
            features, _ = TextAnomalyFeatures.extract(text)
            text_features.append(features)
        
        # Train content detector
        embeddings_array = np.array(embeddings)
        content_metrics = self.content_detector.fit(
            embeddings_array,
            feature_names=[f"emb_{i}" for i in range(embeddings_array.shape[1])]
        )
        
        # Train statistical detector
        features_array = np.array(text_features)
        _, feature_names = TextAnomalyFeatures.extract("")
        stats_metrics = self.statistical_detector.fit(
            features_array,
            feature_names=feature_names
        )
        
        return {
            "content_detector": content_metrics,
            "statistical_detector": stats_metrics,
            "documents_used": len(documents)
        }
