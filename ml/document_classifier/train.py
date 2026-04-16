"""
Classifier Training Script

Provides utilities for training the document classifier:
- Generate training data from labeled documents
- Train and evaluate model
- Export metrics

Usage:
    python -m ml.document_classifier.train --data_path ./training_data
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np

from ml.document_classifier.model import DocumentClassifier
from ml.embeddings.generator import EmbeddingGenerator


class ClassifierTrainer:
    """
    Training pipeline for document classifier.
    
    Handles:
    - Loading training data
    - Generating embeddings
    - Training model
    - Evaluation and metrics
    """
    
    def __init__(self, use_local_embeddings: bool = False):
        """Initialize trainer."""
        self.embedding_generator = EmbeddingGenerator(use_local=use_local_embeddings)
        self.classifier = DocumentClassifier(
            embedding_dim=self.embedding_generator.dimension
        )
    
    async def prepare_training_data(
        self,
        data: List[Dict[str, str]]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare training data by generating embeddings.
        
        Args:
            data: List of dicts with 'text' and 'label' keys
            
        Returns:
            Tuple of (embeddings array, labels list)
        """
        texts = [d['text'] for d in data]
        labels = [d['label'] for d in data]
        
        # Generate embeddings in batches
        results = await self.embedding_generator.generate_embeddings(texts)
        embeddings = np.array([r.embedding for r in results])
        
        return embeddings, labels
    
    async def train(
        self,
        training_data: List[Dict[str, str]],
        test_size: float = 0.2
    ) -> Dict[str, Any]:
        """
        Train the classifier.
        
        Args:
            training_data: List of {'text': ..., 'label': ...}
            test_size: Fraction for test set
            
        Returns:
            Training metrics
        """
        print(f"Preparing {len(training_data)} samples...")
        embeddings, labels = await self.prepare_training_data(training_data)
        
        print("Training classifier...")
        metrics = self.classifier.train(embeddings, labels, test_size)
        
        print(f"Training complete. Accuracy: {metrics['accuracy']:.2%}")
        return metrics
    
    def create_synthetic_data(self) -> List[Dict[str, str]]:
        """
        Create synthetic training data for demo purposes.
        
        In production, you would load real labeled documents.
        """
        synthetic_data = [
            # Reports
            {"text": "This quarterly report summarizes our financial performance and key metrics for Q3 2024.", "label": "report"},
            {"text": "Annual business review with executive summary of operations and strategic initiatives.", "label": "report"},
            {"text": "Market analysis report covering industry trends and competitive landscape.", "label": "report"},
            {"text": "Progress report on project milestones and deliverables achieved this month.", "label": "report"},
            
            # Invoices
            {"text": "Invoice #12345. Bill to: Acme Corp. Total amount due: $5,432.00. Payment terms: Net 30.", "label": "invoice"},
            {"text": "Purchase order invoice for office supplies. Quantity: 100 units. Unit price: $25.00.", "label": "invoice"},
            {"text": "Service invoice for consulting services rendered. Hours: 40. Rate: $150/hr.", "label": "invoice"},
            {"text": "Monthly subscription invoice. Service period: January 2024. Amount: $99.00.", "label": "invoice"},
            
            # Contracts
            {"text": "This Service Agreement is entered into by and between the parties. Terms and conditions apply.", "label": "contract"},
            {"text": "Employment contract outlining compensation, benefits, and termination clauses.", "label": "contract"},
            {"text": "Non-disclosure agreement to protect confidential business information.", "label": "contract"},
            {"text": "Software licensing agreement with terms of use and restrictions.", "label": "contract"},
            
            # Emails
            {"text": "Hi team, Just wanted to follow up on our meeting yesterday. Please review the attached.", "label": "email"},
            {"text": "Dear Customer, Thank you for your inquiry. We will respond within 24 hours.", "label": "email"},
            {"text": "Re: Project Update - The deadline has been extended to next Friday.", "label": "email"},
            {"text": "FYI: New policy changes will take effect starting next month. See details below.", "label": "email"},
            
            # Legal
            {"text": "WHEREAS the parties wish to establish legal terms governing their relationship.", "label": "legal"},
            {"text": "Terms of Service: By using this service, you agree to be bound by these terms.", "label": "legal"},
            {"text": "Privacy Policy: We collect and process personal data in accordance with GDPR.", "label": "legal"},
            {"text": "Intellectual property rights and ownership of created materials.", "label": "legal"},
            
            # Technical
            {"text": "API Documentation: GET /users returns a list of all users. Authentication required.", "label": "technical"},
            {"text": "System architecture diagram showing microservices and database connections.", "label": "technical"},
            {"text": "Installation guide: Run pip install package-name. Configure environment variables.", "label": "technical"},
            {"text": "Error handling: Exception raised when input validation fails. Status code 400.", "label": "technical"},
            
            # Other
            {"text": "Meeting notes from weekly standup. Attendance: John, Jane, Bob.", "label": "other"},
            {"text": "Product catalog with item descriptions and pricing information.", "label": "other"},
            {"text": "Company newsletter with updates on events and achievements.", "label": "other"},
            {"text": "Training materials for new employee onboarding process.", "label": "other"},
        ]
        
        # Duplicate with variations for more data
        expanded_data = []
        for item in synthetic_data:
            expanded_data.append(item)
            # Add variation
            expanded_data.append({
                "text": item["text"] + " Additional context and details included.",
                "label": item["label"]
            })
        
        return expanded_data


async def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train document classifier")
    parser.add_argument("--data_path", help="Path to training data JSON")
    parser.add_argument("--use_synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--local_embeddings", action="store_true", help="Use local embeddings")
    args = parser.parse_args()
    
    trainer = ClassifierTrainer(use_local_embeddings=args.local_embeddings)
    
    if args.data_path:
        # Load from file
        with open(args.data_path) as f:
            training_data = json.load(f)
    else:
        # Use synthetic data
        print("Using synthetic training data...")
        training_data = trainer.create_synthetic_data()
    
    metrics = await trainer.train(training_data)
    
    print("\nTraining Results:")
    print(f"  Accuracy: {metrics['accuracy']:.2%}")
    print(f"  Train size: {metrics['train_size']}")
    print(f"  Test size: {metrics['test_size']}")
    print(f"  Model version: {metrics['version']}")


if __name__ == "__main__":
    asyncio.run(main())
