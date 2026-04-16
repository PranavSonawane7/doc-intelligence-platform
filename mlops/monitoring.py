"""
Model Monitoring

Tracks model performance and health:
- Prediction metrics
- Data drift detection
- Latency monitoring
- Alert thresholds
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict

import numpy as np

from app.config import get_settings

settings = get_settings()


@dataclass
class PredictionLog:
    """Log of a single prediction."""
    timestamp: str
    model_name: str
    model_version: str
    input_hash: str
    prediction: Any
    confidence: float
    latency_ms: float
    metadata: Dict[str, Any]


@dataclass
class ModelMetrics:
    """Aggregated model metrics."""
    model_name: str
    model_version: str
    period_start: str
    period_end: str
    total_predictions: int
    avg_confidence: float
    avg_latency_ms: float
    prediction_distribution: Dict[str, int]
    error_count: int
    error_rate: float


class ModelMonitor:
    """
    Monitors model performance in production.
    
    Features:
    - Prediction logging
    - Metrics aggregation
    - Drift detection
    - Alerting
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """Initialize monitor."""
        self.storage_path = Path(storage_path or settings.model_storage_path) / "monitoring"
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.logs_path = self.storage_path / "logs"
        self.logs_path.mkdir(exist_ok=True)
        
        self.metrics_path = self.storage_path / "metrics"
        self.metrics_path.mkdir(exist_ok=True)
        
        # In-memory buffer for batch writes
        self._log_buffer: List[PredictionLog] = []
        self._buffer_size = 100
    
    def log_prediction(
        self,
        model_name: str,
        model_version: str,
        input_data: Any,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log a prediction for monitoring.
        
        Args:
            model_name: Name of the model
            model_version: Version of the model
            input_data: Input used for prediction (hashed)
            prediction: Model output
            confidence: Prediction confidence
            latency_ms: Prediction latency
            metadata: Additional metadata
        """
        log = PredictionLog(
            timestamp=datetime.utcnow().isoformat(),
            model_name=model_name,
            model_version=model_version,
            input_hash=str(hash(str(input_data)))[:16],
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms,
            metadata=metadata or {}
        )
        
        self._log_buffer.append(log)
        
        # Flush if buffer full
        if len(self._log_buffer) >= self._buffer_size:
            self._flush_logs()
    
    def _flush_logs(self):
        """Write buffered logs to disk."""
        if not self._log_buffer:
            return
        
        # Group by model and date
        grouped = defaultdict(list)
        for log in self._log_buffer:
            date = log.timestamp[:10]
            key = f"{log.model_name}_{date}"
            grouped[key].append(asdict(log))
        
        # Write to files
        for key, logs in grouped.items():
            log_file = self.logs_path / f"{key}.jsonl"
            with open(log_file, 'a') as f:
                for log in logs:
                    f.write(json.dumps(log) + '\n')
        
        self._log_buffer.clear()
    
    def get_metrics(
        self,
        model_name: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> ModelMetrics:
        """
        Get aggregated metrics for a model.
        
        Args:
            model_name: Model to get metrics for
            start_date: Start of period (default: 24 hours ago)
            end_date: End of period (default: now)
            
        Returns:
            ModelMetrics object
        """
        if not start_date:
            start_date = datetime.utcnow() - timedelta(hours=24)
        if not end_date:
            end_date = datetime.utcnow()
        
        # Flush any buffered logs
        self._flush_logs()
        
        # Load logs for date range
        logs = self._load_logs(model_name, start_date, end_date)
        
        if not logs:
            return ModelMetrics(
                model_name=model_name,
                model_version="unknown",
                period_start=start_date.isoformat(),
                period_end=end_date.isoformat(),
                total_predictions=0,
                avg_confidence=0.0,
                avg_latency_ms=0.0,
                prediction_distribution={},
                error_count=0,
                error_rate=0.0
            )
        
        # Aggregate metrics
        confidences = [log.confidence for log in logs]
        latencies = [log.latency_ms for log in logs]
        predictions = [str(log.prediction) for log in logs]
        errors = [log for log in logs if log.metadata.get("error")]
        
        # Prediction distribution
        pred_counts = defaultdict(int)
        for pred in predictions:
            pred_counts[pred] += 1
        
        return ModelMetrics(
            model_name=model_name,
            model_version=logs[0].model_version if logs else "unknown",
            period_start=start_date.isoformat(),
            period_end=end_date.isoformat(),
            total_predictions=len(logs),
            avg_confidence=float(np.mean(confidences)),
            avg_latency_ms=float(np.mean(latencies)),
            prediction_distribution=dict(pred_counts),
            error_count=len(errors),
            error_rate=len(errors) / len(logs) if logs else 0.0
        )
    
    def _load_logs(
        self,
        model_name: str,
        start_date: datetime,
        end_date: datetime
    ) -> List[PredictionLog]:
        """Load logs for a date range."""
        logs = []
        
        current_date = start_date
        while current_date <= end_date:
            date_str = current_date.strftime("%Y-%m-%d")
            log_file = self.logs_path / f"{model_name}_{date_str}.jsonl"
            
            if log_file.exists():
                with open(log_file) as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            log_time = datetime.fromisoformat(data["timestamp"])
                            
                            if start_date <= log_time <= end_date:
                                logs.append(PredictionLog(**data))
                        except (json.JSONDecodeError, KeyError):
                            continue
            
            current_date += timedelta(days=1)
        
        return logs
    
    def detect_drift(
        self,
        model_name: str,
        reference_period_days: int = 7,
        current_period_days: int = 1
    ) -> Dict[str, Any]:
        """
        Detect data/prediction drift.
        
        Compares recent predictions against a reference period.
        
        Returns:
            Drift detection results
        """
        now = datetime.utcnow()
        
        # Get reference period metrics
        ref_start = now - timedelta(days=reference_period_days)
        ref_end = now - timedelta(days=current_period_days)
        ref_metrics = self.get_metrics(model_name, ref_start, ref_end)
        
        # Get current period metrics
        cur_start = now - timedelta(days=current_period_days)
        cur_metrics = self.get_metrics(model_name, cur_start, now)
        
        # Calculate drift indicators
        drift_results = {
            "reference_period": {
                "start": ref_start.isoformat(),
                "end": ref_end.isoformat(),
                "predictions": ref_metrics.total_predictions,
                "avg_confidence": ref_metrics.avg_confidence
            },
            "current_period": {
                "start": cur_start.isoformat(),
                "end": now.isoformat(),
                "predictions": cur_metrics.total_predictions,
                "avg_confidence": cur_metrics.avg_confidence
            },
            "drift_detected": False,
            "drift_indicators": []
        }
        
        # Check confidence drift
        if ref_metrics.avg_confidence > 0:
            confidence_change = (
                (cur_metrics.avg_confidence - ref_metrics.avg_confidence) 
                / ref_metrics.avg_confidence
            )
            if abs(confidence_change) > 0.1:  # 10% threshold
                drift_results["drift_detected"] = True
                drift_results["drift_indicators"].append({
                    "type": "confidence_drift",
                    "change_percent": confidence_change * 100
                })
        
        # Check prediction distribution drift
        if ref_metrics.prediction_distribution and cur_metrics.prediction_distribution:
            # Simple check: new categories appearing
            ref_classes = set(ref_metrics.prediction_distribution.keys())
            cur_classes = set(cur_metrics.prediction_distribution.keys())
            new_classes = cur_classes - ref_classes
            
            if new_classes:
                drift_results["drift_detected"] = True
                drift_results["drift_indicators"].append({
                    "type": "distribution_drift",
                    "new_classes": list(new_classes)
                })
        
        return drift_results
    
    def check_alerts(self, model_name: str) -> List[Dict[str, Any]]:
        """
        Check for alert conditions.
        
        Returns:
            List of active alerts
        """
        alerts = []
        metrics = self.get_metrics(model_name)
        
        # High error rate alert
        if metrics.error_rate > 0.05:  # 5% threshold
            alerts.append({
                "type": "high_error_rate",
                "severity": "critical" if metrics.error_rate > 0.1 else "warning",
                "message": f"Error rate is {metrics.error_rate:.1%}",
                "value": metrics.error_rate
            })
        
        # Low confidence alert
        if metrics.avg_confidence < 0.5:
            alerts.append({
                "type": "low_confidence",
                "severity": "warning",
                "message": f"Average confidence is {metrics.avg_confidence:.1%}",
                "value": metrics.avg_confidence
            })
        
        # High latency alert
        if metrics.avg_latency_ms > 1000:  # 1 second threshold
            alerts.append({
                "type": "high_latency",
                "severity": "warning",
                "message": f"Average latency is {metrics.avg_latency_ms:.0f}ms",
                "value": metrics.avg_latency_ms
            })
        
        return alerts
