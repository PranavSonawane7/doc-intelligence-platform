"""
Anomaly Detector Training Script

Train anomaly detection models on document corpus.

Usage:
    python -m ml.anomaly_detector.train --data_path ./documents
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import List, Dict

import numpy as np

from ml.anomaly_detector.inference import AnomalyDetectionService


async def train_from_documents(
    documents: List[Dict[str, str]],
    use_local: bool = False
) -> Dict:
    """
    Train anomaly detectors from document list.
    
    Args:
        documents: List of {'text': ..., 'document_id': ...}
        use_local: Use local embeddings
        
    Returns:
        Training metrics
    """
    service = AnomalyDetectionService(use_local_embeddings=use_local)
    metrics = await service.train_baseline(documents)
    return metrics


def create_sample_documents() -> List[Dict[str, str]]:
    """Create sample documents for training."""
    samples = [
        # Normal documents
        {"text": "This is a standard business report discussing quarterly performance metrics and key initiatives.", "document_id": "doc_1"},
        {"text": "Meeting notes from the weekly team standup covering project updates and blockers.", "document_id": "doc_2"},
        {"text": "Technical documentation describing the API endpoints and authentication methods.", "document_id": "doc_3"},
        {"text": "Invoice for consulting services rendered during the month of January.", "document_id": "doc_4"},
        {"text": "Employee onboarding guide with information about company policies and procedures.", "document_id": "doc_5"},
        {"text": "Product specification document outlining features and requirements.", "document_id": "doc_6"},
        {"text": "Customer feedback summary with common themes and suggestions.", "document_id": "doc_7"},
        {"text": "Marketing campaign results showing engagement metrics and ROI.", "document_id": "doc_8"},
        {"text": "Legal agreement between parties establishing terms of partnership.", "document_id": "doc_9"},
        {"text": "Research paper discussing machine learning approaches for text classification.", "document_id": "doc_10"},
        
        # More normal documents for training
        {"text": "Budget proposal for the upcoming fiscal year with detailed expense breakdown.", "document_id": "doc_11"},
        {"text": "Status update on the infrastructure migration project.", "document_id": "doc_12"},
        {"text": "Training materials for new software deployment.", "document_id": "doc_13"},
        {"text": "Customer support ticket summary and resolution statistics.", "document_id": "doc_14"},
        {"text": "Annual review document highlighting achievements and areas for improvement.", "document_id": "doc_15"},
    ]
    
    return samples


async def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train anomaly detector")
    parser.add_argument("--data_path", help="Path to documents JSON")
    parser.add_argument("--use_sample", action="store_true", help="Use sample data")
    parser.add_argument("--local", action="store_true", help="Use local embeddings")
    args = parser.parse_args()
    
    if args.data_path:
        with open(args.data_path) as f:
            documents = json.load(f)
    else:
        print("Using sample documents for training...")
        documents = create_sample_documents()
    
    print(f"Training on {len(documents)} documents...")
    metrics = await train_from_documents(documents, use_local=args.local)
    
    print("\nTraining Results:")
    print(f"  Content detector:")
    print(f"    - Samples: {metrics['content_detector']['n_samples']}")
    print(f"    - Features: {metrics['content_detector']['n_features']}")
    print(f"    - Anomalies found: {metrics['content_detector']['anomalies_found']}")
    
    print(f"  Statistical detector:")
    print(f"    - Samples: {metrics['statistical_detector']['n_samples']}")
    print(f"    - Features: {metrics['statistical_detector']['n_features']}")
    print(f"    - Anomalies found: {metrics['statistical_detector']['anomalies_found']}")


if __name__ == "__main__":
    asyncio.run(main())
