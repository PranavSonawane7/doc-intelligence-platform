"""
Model Registry

Manages model versions and lifecycle:
- Version tracking
- Model storage
- A/B testing support
- Rollback capability
"""

import os
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from app.config import get_settings

settings = get_settings()


@dataclass
class ModelVersion:
    """Model version metadata."""
    model_name: str
    version: str
    created_at: str
    metrics: Dict[str, float]
    parameters: Dict[str, Any]
    status: str  # 'staging', 'production', 'archived'
    path: str
    description: Optional[str] = None


class ModelRegistry:
    """
    Simple file-based model registry.
    
    For production, consider:
    - MLflow
    - DVC
    - Weights & Biases
    - AWS SageMaker Model Registry
    """
    
    def __init__(self, registry_path: Optional[str] = None):
        """Initialize model registry."""
        self.registry_path = Path(registry_path or settings.model_storage_path) / "registry"
        self.registry_path.mkdir(parents=True, exist_ok=True)
        
        self.index_file = self.registry_path / "index.json"
        self._load_index()
    
    def _load_index(self):
        """Load registry index."""
        if self.index_file.exists():
            with open(self.index_file) as f:
                self.index = json.load(f)
        else:
            self.index = {"models": {}}
    
    def _save_index(self):
        """Save registry index."""
        with open(self.index_file, 'w') as f:
            json.dump(self.index, f, indent=2)
    
    def register_model(
        self,
        model_name: str,
        version: str,
        source_path: str,
        metrics: Dict[str, float],
        parameters: Dict[str, Any],
        description: Optional[str] = None
    ) -> ModelVersion:
        """
        Register a new model version.
        
        Args:
            model_name: Name of the model (e.g., 'classifier', 'anomaly_detector')
            version: Version string (e.g., '1.0.0')
            source_path: Path to model files
            metrics: Training/evaluation metrics
            parameters: Model hyperparameters
            description: Optional description
            
        Returns:
            ModelVersion object
        """
        # Create model directory
        model_dir = self.registry_path / model_name / version
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy model files
        if os.path.isdir(source_path):
            shutil.copytree(source_path, model_dir / "artifacts", dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, model_dir / "artifacts")
        
        # Create version metadata
        model_version = ModelVersion(
            model_name=model_name,
            version=version,
            created_at=datetime.utcnow().isoformat(),
            metrics=metrics,
            parameters=parameters,
            status="staging",
            path=str(model_dir),
            description=description
        )
        
        # Update index
        if model_name not in self.index["models"]:
            self.index["models"][model_name] = {"versions": {}, "production": None}
        
        self.index["models"][model_name]["versions"][version] = asdict(model_version)
        self._save_index()
        
        # Save metadata file
        with open(model_dir / "metadata.json", 'w') as f:
            json.dump(asdict(model_version), f, indent=2)
        
        return model_version
    
    def promote_to_production(self, model_name: str, version: str) -> bool:
        """
        Promote a model version to production.
        
        Args:
            model_name: Model name
            version: Version to promote
            
        Returns:
            Success status
        """
        if model_name not in self.index["models"]:
            return False
        
        if version not in self.index["models"][model_name]["versions"]:
            return False
        
        # Archive current production
        current_prod = self.index["models"][model_name].get("production")
        if current_prod:
            self.index["models"][model_name]["versions"][current_prod]["status"] = "archived"
        
        # Promote new version
        self.index["models"][model_name]["versions"][version]["status"] = "production"
        self.index["models"][model_name]["production"] = version
        
        self._save_index()
        return True
    
    def get_production_model(self, model_name: str) -> Optional[ModelVersion]:
        """Get current production model version."""
        if model_name not in self.index["models"]:
            return None
        
        prod_version = self.index["models"][model_name].get("production")
        if not prod_version:
            return None
        
        version_data = self.index["models"][model_name]["versions"][prod_version]
        return ModelVersion(**version_data)
    
    def get_model_version(
        self,
        model_name: str,
        version: str
    ) -> Optional[ModelVersion]:
        """Get specific model version."""
        if model_name not in self.index["models"]:
            return None
        
        if version not in self.index["models"][model_name]["versions"]:
            return None
        
        version_data = self.index["models"][model_name]["versions"][version]
        return ModelVersion(**version_data)
    
    def list_versions(self, model_name: str) -> List[ModelVersion]:
        """List all versions of a model."""
        if model_name not in self.index["models"]:
            return []
        
        versions = []
        for version_data in self.index["models"][model_name]["versions"].values():
            versions.append(ModelVersion(**version_data))
        
        return sorted(versions, key=lambda v: v.created_at, reverse=True)
    
    def list_models(self) -> List[str]:
        """List all registered models."""
        return list(self.index["models"].keys())
    
    def rollback(self, model_name: str) -> Optional[str]:
        """
        Rollback to previous production version.
        
        Returns:
            New production version or None if no previous version
        """
        if model_name not in self.index["models"]:
            return None
        
        versions = self.list_versions(model_name)
        
        # Find previous production (now archived)
        archived = [v for v in versions if v.status == "archived"]
        
        if not archived:
            return None
        
        # Promote most recently archived
        previous = archived[0]
        self.promote_to_production(model_name, previous.version)
        
        return previous.version
    
    def delete_version(self, model_name: str, version: str) -> bool:
        """Delete a model version (cannot delete production)."""
        if model_name not in self.index["models"]:
            return False
        
        version_data = self.index["models"][model_name]["versions"].get(version)
        if not version_data:
            return False
        
        if version_data["status"] == "production":
            return False  # Cannot delete production
        
        # Remove from index
        del self.index["models"][model_name]["versions"][version]
        self._save_index()
        
        # Remove files
        model_dir = self.registry_path / model_name / version
        if model_dir.exists():
            shutil.rmtree(model_dir)
        
        return True
