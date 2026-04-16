"""
Classifier Tests

Tests for document classification.
"""

import pytest
import numpy as np

from ml.document_classifier.model import DocumentClassifier, ClassificationPrediction


def test_classifier_initialization():
    """Test classifier initializes correctly."""
    classifier = DocumentClassifier(embedding_dim=384)
    
    assert classifier.embedding_dim == 384
    assert len(classifier.categories) == 7


def test_classifier_categories():
    """Test classifier has expected categories."""
    classifier = DocumentClassifier()
    
    expected = ["report", "invoice", "contract", "email", "legal", "technical", "other"]
    assert classifier.categories == expected


def test_default_prediction():
    """Test classifier returns default when not trained."""
    classifier = DocumentClassifier()
    
    # Create fake embedding
    embedding = np.random.randn(1536).astype(np.float32)
    
    result = classifier.predict(embedding)
    
    assert isinstance(result, ClassificationPrediction)
    assert result.predicted_class == "other"
    assert result.confidence == 0.0


def test_train_and_predict():
    """Test training and prediction pipeline."""
    classifier = DocumentClassifier(embedding_dim=10)
    
    # Create synthetic training data
    np.random.seed(42)
    n_samples = 100
    embeddings = np.random.randn(n_samples, 10).astype(np.float32)
    labels = np.random.choice(classifier.categories, n_samples)
    
    # Train
    metrics = classifier.train(embeddings, list(labels), test_size=0.2)
    
    assert "accuracy" in metrics
    assert metrics["accuracy"] >= 0.0
    assert classifier.is_trained
    
    # Predict
    test_embedding = np.random.randn(10).astype(np.float32)
    result = classifier.predict(test_embedding)
    
    assert result.predicted_class in classifier.categories
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.all_probabilities) == len(classifier.categories)


def test_batch_prediction():
    """Test batch prediction."""
    classifier = DocumentClassifier(embedding_dim=10)
    
    # Train first
    np.random.seed(42)
    embeddings = np.random.randn(100, 10).astype(np.float32)
    labels = np.random.choice(classifier.categories, 100)
    classifier.train(embeddings, list(labels))
    
    # Batch predict
    test_embeddings = np.random.randn(5, 10).astype(np.float32)
    results = classifier.predict_batch(test_embeddings)
    
    assert len(results) == 5
    assert all(r.predicted_class in classifier.categories for r in results)
