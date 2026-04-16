"""
Batch Inference

Runs batch predictions on large datasets:
- Parallel processing
- Progress tracking
- Result aggregation
- Error handling
"""

import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from app.config import get_settings

settings = get_settings()


@dataclass
class BatchJob:
    """Batch inference job."""
    job_id: str
    model_name: str
    status: str  # 'pending', 'running', 'completed', 'failed'
    total_items: int
    processed_items: int
    failed_items: int
    created_at: str
    started_at: Optional[str]
    completed_at: Optional[str]
    results_path: Optional[str]
    error_message: Optional[str]


class BatchInferenceRunner:
    """
    Runs batch inference jobs.
    
    Features:
    - Parallel execution
    - Progress tracking
    - Checkpointing
    - Result storage
    """
    
    def __init__(
        self,
        output_path: Optional[str] = None,
        max_workers: int = 4
    ):
        """Initialize batch runner."""
        self.output_path = Path(output_path or settings.model_storage_path) / "batch_results"
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.max_workers = max_workers
        self.jobs: Dict[str, BatchJob] = {}
    
    async def run_batch(
        self,
        job_id: str,
        model_name: str,
        data: List[Dict[str, Any]],
        inference_fn: Callable,
        batch_size: int = 100
    ) -> BatchJob:
        """
        Run batch inference.
        
        Args:
            job_id: Unique job identifier
            model_name: Model being used
            data: List of input items
            inference_fn: Async function for inference
            batch_size: Items per batch
            
        Returns:
            BatchJob with results
        """
        # Create job
        job = BatchJob(
            job_id=job_id,
            model_name=model_name,
            status="pending",
            total_items=len(data),
            processed_items=0,
            failed_items=0,
            created_at=datetime.utcnow().isoformat(),
            started_at=None,
            completed_at=None,
            results_path=None,
            error_message=None
        )
        
        self.jobs[job_id] = job
        
        # Run inference
        try:
            job.status = "running"
            job.started_at = datetime.utcnow().isoformat()
            
            results = []
            errors = []
            
            # Process in batches
            for i in range(0, len(data), batch_size):
                batch = data[i:i + batch_size]
                
                # Run batch
                batch_results = await self._process_batch(
                    batch, inference_fn
                )
                
                for item, result in zip(batch, batch_results):
                    if result.get("error"):
                        errors.append({
                            "item": item,
                            "error": result["error"]
                        })
                        job.failed_items += 1
                    else:
                        results.append({
                            "input": item,
                            "output": result
                        })
                    job.processed_items += 1
            
            # Save results
            results_file = self.output_path / f"{job_id}_results.json"
            with open(results_file, 'w') as f:
                json.dump({
                    "job_id": job_id,
                    "model": model_name,
                    "total": len(data),
                    "successful": len(results),
                    "failed": len(errors),
                    "results": results,
                    "errors": errors
                }, f, indent=2)
            
            job.results_path = str(results_file)
            job.status = "completed"
            job.completed_at = datetime.utcnow().isoformat()
            
        except Exception as e:
            job.status = "failed"
            job.error_message = str(e)
            job.completed_at = datetime.utcnow().isoformat()
        
        return job
    
    async def _process_batch(
        self,
        batch: List[Dict[str, Any]],
        inference_fn: Callable
    ) -> List[Dict[str, Any]]:
        """Process a single batch."""
        results = []
        
        # Process items concurrently
        tasks = [
            self._safe_inference(item, inference_fn)
            for item in batch
        ]
        
        results = await asyncio.gather(*tasks)
        return results
    
    async def _safe_inference(
        self,
        item: Dict[str, Any],
        inference_fn: Callable
    ) -> Dict[str, Any]:
        """Run inference with error handling."""
        try:
            result = await inference_fn(item)
            return result
        except Exception as e:
            return {"error": str(e)}
    
    def get_job_status(self, job_id: str) -> Optional[BatchJob]:
        """Get job status."""
        return self.jobs.get(job_id)
    
    def list_jobs(self, status: Optional[str] = None) -> List[BatchJob]:
        """List all jobs, optionally filtered by status."""
        jobs = list(self.jobs.values())
        
        if status:
            jobs = [j for j in jobs if j.status == status]
        
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)
    
    def get_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get job results."""
        job = self.jobs.get(job_id)
        
        if not job or not job.results_path:
            return None
        
        results_file = Path(job.results_path)
        if not results_file.exists():
            return None
        
        with open(results_file) as f:
            return json.load(f)
    
    def cleanup_old_jobs(self, days: int = 7):
        """Remove jobs older than specified days."""
        cutoff = datetime.utcnow().timestamp() - (days * 86400)
        
        to_remove = []
        for job_id, job in self.jobs.items():
            job_time = datetime.fromisoformat(job.created_at).timestamp()
            if job_time < cutoff:
                to_remove.append(job_id)
                
                # Remove results file
                if job.results_path:
                    results_file = Path(job.results_path)
                    if results_file.exists():
                        results_file.unlink()
        
        for job_id in to_remove:
            del self.jobs[job_id]
        
        return len(to_remove)


# Example inference functions
async def classify_batch_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Example: Classify a document."""
    from ml.document_classifier.inference import ClassificationService
    
    service = ClassificationService()
    result = await service.classify_text(
        text=item.get("text", ""),
        document_id=item.get("id", "unknown")
    )
    
    return {
        "id": item.get("id"),
        "predicted_class": result.predicted_class,
        "confidence": result.confidence
    }


async def detect_anomalies_batch_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Example: Detect anomalies in a document."""
    from ml.anomaly_detector.inference import AnomalyDetectionService
    
    service = AnomalyDetectionService()
    result = await service.detect_anomalies(
        text=item.get("text", ""),
        document_id=item.get("id", "unknown")
    )
    
    return {
        "id": item.get("id"),
        "is_anomaly": result.is_anomaly,
        "anomaly_score": result.overall_score
    }
