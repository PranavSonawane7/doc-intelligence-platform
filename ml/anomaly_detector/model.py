"""
Anomaly Detection Model

Uses Isolation Forest for detecting unusual patterns in:
- Document embeddings (content-based anomalies)
- Structured data (CSV/log files)
- Text statistics (length, complexity)

Isolation Forest works by:
1. Building random trees that isolate observations
2. Anomalies are isolated faster (shorter path length)
3. No need for labeled data (unsupervised)
"""

import pickle
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.config import get_settings

settings = get_settings()


@dataclass
class AnomalyPrediction:
    """Single anomaly prediction."""
    is_anomaly: bool
    anomaly_score: float  # -1 (anomaly) to 1 (normal)
    features_used: List[str]
    anomaly_details: List[Dict[str, Any]]


class AnomalyDetector:
    """
    Isolation Forest-based anomaly detector.
    
    Features:
    - Embedding-based detection (semantic anomalies)
    - Statistical feature detection
    - Combined approach
    - Explanation of anomalies
    """
    
    VERSION = "1.0.0"
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        contamination: float = 0.1,
        n_estimators: int = 100
    ):
        """
        Initialize anomaly detector.
        
        Args:
            model_path: Path to save/load model
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees in forest
        """
        self.model_path = Path(model_path or settings.model_storage_path) / "anomaly"
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        self.contamination = contamination
        self.n_estimators = n_estimators
        
        self.model: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        
        self._load_model()
    
    def _load_model(self) -> bool:
        """Load model from disk."""
        model_file = self.model_path / "isolation_forest.pkl"
        
        if model_file.exists():
            with open(model_file, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.feature_names = data.get('feature_names', [])
                return True
        
        return False
    
    def save_model(self):
        """Save model to disk."""
        model_file = self.model_path / "isolation_forest.pkl"
        
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'version': self.VERSION
            }, f)
    
    def fit(
        self,
        features: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Fit the anomaly detector.
        
        Args:
            features: Training features (n_samples, n_features)
            feature_names: Names of features for interpretation
            
        Returns:
            Training metrics
        """
        self.feature_names = feature_names or [f"feature_{i}" for i in range(features.shape[1])]
        
        # Scale features
        self.scaler = StandardScaler()
        features_scaled = self.scaler.fit_transform(features)
        
        # Train Isolation Forest
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(features_scaled)
        
        # Get training predictions
        predictions = self.model.predict(features_scaled)
        anomaly_count = (predictions == -1).sum()
        
        self.save_model()
        
        return {
            'n_samples': len(features),
            'n_features': features.shape[1],
            'anomalies_found': int(anomaly_count),
            'anomaly_rate': float(anomaly_count / len(features)),
            'version': self.VERSION
        }
    
    def predict(self, features: np.ndarray) -> AnomalyPrediction:
        """
        Predict if a sample is an anomaly.
        
        Args:
            features: Feature vector (1D or 2D)
            
        Returns:
            AnomalyPrediction with score and details
        """
        if self.model is None:
            return self._default_prediction()
        
        # Reshape if needed
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Scale
        features_scaled = self.scaler.transform(features)
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        score = self.model.decision_function(features_scaled)[0]
        
        # Normalize score to -1 to 1 range
        normalized_score = float(np.clip(score, -1, 1))
        
        # Analyze features for anomaly details
        details = self._analyze_features(features[0], features_scaled[0])
        
        return AnomalyPrediction(
            is_anomaly=(prediction == -1),
            anomaly_score=normalized_score,
            features_used=self.feature_names,
            anomaly_details=details
        )
    
    def predict_batch(
        self,
        features: np.ndarray
    ) -> List[AnomalyPrediction]:
        """Predict anomalies for multiple samples."""
        if self.model is None:
            return [self._default_prediction() for _ in range(len(features))]
        
        features_scaled = self.scaler.transform(features)
        predictions = self.model.predict(features_scaled)
        scores = self.model.decision_function(features_scaled)
        
        results = []
        for i in range(len(features)):
            details = self._analyze_features(features[i], features_scaled[i])
            
            results.append(AnomalyPrediction(
                is_anomaly=(predictions[i] == -1),
                anomaly_score=float(np.clip(scores[i], -1, 1)),
                features_used=self.feature_names,
                anomaly_details=details
            ))
        
        return results
    
    def _analyze_features(
        self,
        original: np.ndarray,
        scaled: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Analyze which features contribute to anomaly score.
        
        Returns features with extreme values.
        """
        details = []
        
        for i, (orig, scale, name) in enumerate(zip(original, scaled, self.feature_names)):
            # Flag features with extreme scaled values
            if abs(scale) > 2.0:  # More than 2 standard deviations
                severity = "high" if abs(scale) > 3.0 else "medium"
                details.append({
                    "feature": name,
                    "value": float(orig),
                    "z_score": float(scale),
                    "severity": severity,
                    "direction": "high" if scale > 0 else "low"
                })
        
        return sorted(details, key=lambda x: abs(x["z_score"]), reverse=True)[:5]
    
    def _default_prediction(self) -> AnomalyPrediction:
        """Return default prediction when model not trained."""
        return AnomalyPrediction(
            is_anomaly=False,
            anomaly_score=0.0,
            features_used=[],
            anomaly_details=[]
        )
    
    @property
    def is_trained(self) -> bool:
        """Check if model is trained."""
        return self.model is not None


class TextAnomalyFeatures:
    """
    Extract features from text for anomaly detection.
    
    Features:
    - Length statistics
    - Vocabulary diversity
    - Sentence structure
    - Special character ratios
    """
    
    @staticmethod
    def extract(text: str) -> Tuple[np.ndarray, List[str]]:
        """
        Extract statistical features from text.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (features array, feature names)
        """
        words = text.split()
        sentences = text.split('.')
        
        features = []
        names = []
        
        # Length features
        features.append(len(text))
        names.append("char_count")
        
        features.append(len(words))
        names.append("word_count")
        
        features.append(len(sentences))
        names.append("sentence_count")
        
        # Average lengths
        features.append(np.mean([len(w) for w in words]) if words else 0)
        names.append("avg_word_length")
        
        features.append(np.mean([len(s) for s in sentences]) if sentences else 0)
        names.append("avg_sentence_length")
        
        # Vocabulary diversity
        unique_words = len(set(w.lower() for w in words))
        features.append(unique_words / len(words) if words else 0)
        names.append("vocabulary_diversity")
        
        # Special character ratio
        special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
        features.append(special_chars / len(text) if text else 0)
        names.append("special_char_ratio")
        
        # Digit ratio
        digits = sum(1 for c in text if c.isdigit())
        features.append(digits / len(text) if text else 0)
        names.append("digit_ratio")
        
        # Uppercase ratio
        upper = sum(1 for c in text if c.isupper())
        features.append(upper / len(text) if text else 0)
        names.append("uppercase_ratio")
        
        # Whitespace ratio
        whitespace = sum(1 for c in text if c.isspace())
        features.append(whitespace / len(text) if text else 0)
        names.append("whitespace_ratio")
        
        return np.array(features, dtype=np.float32), names
