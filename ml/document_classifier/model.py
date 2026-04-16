"""
Document Classifier Model

Classifies documents into categories using:
- BERT embeddings for text representation
- Logistic Regression / SVM for classification

Categories:
- Report
- Invoice
- Contract
- Email
- Legal
- Technical
- Other
"""

import os
import pickle
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from app.config import get_settings

settings = get_settings()


@dataclass
class ClassificationPrediction:
    """Single classification prediction."""
    predicted_class: str
    confidence: float
    all_probabilities: Dict[str, float]


class DocumentClassifier:
    """
    Document classifier using embeddings + sklearn.
    
    Architecture:
    1. Text -> Embedding (via BERT/OpenAI)
    2. Embedding -> Classification (Logistic Regression)
    
    This provides interpretability and easy retraining.
    """
    
    CATEGORIES = [
        "report",
        "invoice", 
        "contract",
        "email",
        "legal",
        "technical",
        "other"
    ]
    
    VERSION = "1.0.0"
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        embedding_dim: int = 1536
    ):
        """
        Initialize classifier.
        
        Args:
            model_path: Path to load/save model
            embedding_dim: Dimension of input embeddings
        """
        self.model_path = Path(model_path or settings.model_storage_path) / "classifier"
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        self.embedding_dim = embedding_dim
        self.model: Optional[LogisticRegression] = None
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.CATEGORIES)
        
        # Try to load existing model
        self._load_model()
    
    def _load_model(self) -> bool:
        """Load model from disk if exists."""
        model_file = self.model_path / "classifier.pkl"
        
        if model_file.exists():
            with open(model_file, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.label_encoder = data['label_encoder']
                self.embedding_dim = data.get('embedding_dim', 1536)
                return True
        
        return False
    
    def save_model(self):
        """Save model to disk."""
        model_file = self.model_path / "classifier.pkl"
        
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'label_encoder': self.label_encoder,
                'embedding_dim': self.embedding_dim,
                'version': self.VERSION
            }, f)
    
    def train(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        test_size: float = 0.2
    ) -> Dict[str, Any]:
        """
        Train the classifier.
        
        Args:
            embeddings: Array of document embeddings (n_samples, embedding_dim)
            labels: List of category labels
            test_size: Fraction for test set
            
        Returns:
            Training metrics dict
        """
        # Encode labels
        y = self.label_encoder.transform(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, y, test_size=test_size, stratify=y, random_state=42
        )
        
        # Train logistic regression
        self.model = LogisticRegression(
            max_iter=1000,
            multi_class='multinomial',
            solver='lbfgs',
            class_weight='balanced'
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get detailed report
        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True
        )
        
        # Save model
        self.save_model()
        
        return {
            'accuracy': accuracy,
            'report': report,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'version': self.VERSION
        }
    
    def predict(self, embedding: np.ndarray) -> ClassificationPrediction:
        """
        Predict category for a single document.
        
        Args:
            embedding: Document embedding vector
            
        Returns:
            ClassificationPrediction with class and confidence
        """
        if self.model is None:
            return self._default_prediction()
        
        # Reshape for sklearn
        X = embedding.reshape(1, -1)
        
        # Get probabilities
        probas = self.model.predict_proba(X)[0]
        
        # Get prediction
        pred_idx = np.argmax(probas)
        pred_class = self.label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(probas[pred_idx])
        
        # All probabilities
        all_probs = {
            self.label_encoder.inverse_transform([i])[0]: float(p)
            for i, p in enumerate(probas)
        }
        
        return ClassificationPrediction(
            predicted_class=pred_class,
            confidence=confidence,
            all_probabilities=all_probs
        )
    
    def predict_batch(
        self,
        embeddings: np.ndarray
    ) -> List[ClassificationPrediction]:
        """
        Predict categories for multiple documents.
        
        Args:
            embeddings: Array of embeddings (n_samples, embedding_dim)
            
        Returns:
            List of ClassificationPrediction
        """
        if self.model is None:
            return [self._default_prediction() for _ in range(len(embeddings))]
        
        probas = self.model.predict_proba(embeddings)
        
        results = []
        for proba in probas:
            pred_idx = np.argmax(proba)
            pred_class = self.label_encoder.inverse_transform([pred_idx])[0]
            
            all_probs = {
                self.label_encoder.inverse_transform([i])[0]: float(p)
                for i, p in enumerate(proba)
            }
            
            results.append(ClassificationPrediction(
                predicted_class=pred_class,
                confidence=float(proba[pred_idx]),
                all_probabilities=all_probs
            ))
        
        return results
    
    def _default_prediction(self) -> ClassificationPrediction:
        """Return default prediction when model not trained."""
        return ClassificationPrediction(
            predicted_class="other",
            confidence=0.0,
            all_probabilities={cat: 0.0 for cat in self.CATEGORIES}
        )
    
    @property
    def is_trained(self) -> bool:
        """Check if model is trained."""
        return self.model is not None
    
    @property
    def categories(self) -> List[str]:
        """Get list of categories."""
        return self.CATEGORIES.copy()
