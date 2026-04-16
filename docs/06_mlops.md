# MLOps Guide

## Overview

MLOps (Machine Learning Operations) ensures ML models work reliably in production. This guide covers:

1. **Model Registry** - Version and manage models
2. **Monitoring** - Track performance
3. **Batch Inference** - Process at scale
4. **Celery Tasks** - Async processing

## 1. Model Registry

### What is a Model Registry?

A model registry tracks:
- Model versions
- Training metrics
- Deployment status
- Model lineage

### Using the Registry (`mlops/model_registry.py`)

```python
from mlops.model_registry import ModelRegistry

registry = ModelRegistry()

# Register a new model version
registry.register_model(
    model_name="classifier",
    version="1.0.0",
    source_path="./models/classifier.pkl",
    metrics={"accuracy": 0.95, "f1_score": 0.93},
    parameters={"C": 1.0, "max_iter": 1000},
    description="Initial classifier trained on 1000 samples"
)
```

### Promoting to Production

```python
# Move from staging to production
registry.promote_to_production("classifier", "1.0.0")

# Get current production model
prod_model = registry.get_production_model("classifier")
print(f"Production: {prod_model.version}")
```

### Rollback

```python
# Something went wrong? Rollback!
previous = registry.rollback("classifier")
print(f"Rolled back to: {previous}")
```

### Model Lifecycle

```
┌──────────┐    ┌──────────┐    ┌──────────┐
│  Train   │───▶│ Register │───▶│ Staging  │
└──────────┘    └──────────┘    └────┬─────┘
                                     │
                              ┌──────▼─────┐
                              │ Production │
                              └──────┬─────┘
                                     │
                              ┌──────▼─────┐
                              │  Archived  │
                              └────────────┘
```

## 2. Model Monitoring

### Why Monitor?

- Detect model degradation
- Track prediction quality
- Identify data drift
- Alert on issues

### Logging Predictions (`mlops/monitoring.py`)

```python
from mlops.monitoring import ModelMonitor

monitor = ModelMonitor()

# Log every prediction
monitor.log_prediction(
    model_name="classifier",
    model_version="1.0.0",
    input_data=document_text[:100],  # Hash this
    prediction="report",
    confidence=0.95,
    latency_ms=50.5,
    metadata={"document_id": "abc123"}
)
```

### Getting Metrics

```python
# Get metrics for last 24 hours
metrics = monitor.get_metrics("classifier")

print(f"Total predictions: {metrics.total_predictions}")
print(f"Average confidence: {metrics.avg_confidence:.2%}")
print(f"Average latency: {metrics.avg_latency_ms:.0f}ms")
print(f"Prediction distribution: {metrics.prediction_distribution}")
print(f"Error rate: {metrics.error_rate:.2%}")
```

### Drift Detection

```python
# Compare recent vs historical performance
drift = monitor.detect_drift(
    model_name="classifier",
    reference_period_days=7,  # Last week
    current_period_days=1     # Last day
)

if drift["drift_detected"]:
    print("Warning: Model drift detected!")
    for indicator in drift["drift_indicators"]:
        print(f"  - {indicator['type']}: {indicator}")
```

### Alerts

```python
# Check for alert conditions
alerts = monitor.check_alerts("classifier")

for alert in alerts:
    if alert["severity"] == "critical":
        send_notification(alert)
```

### Key Metrics to Track

| Metric | What it tells you | Alert threshold |
|--------|-------------------|-----------------|
| Prediction latency | Model speed | > 1000ms |
| Confidence scores | Model certainty | < 50% average |
| Error rate | Failures | > 5% |
| Prediction distribution | Class balance | Significant shift |

## 3. Batch Inference

### When to Use Batch

- Processing historical data
- Bulk classification
- Scheduled reports
- A/B testing analysis

### Running Batch Jobs (`mlops/batch_inference.py`)

```python
from mlops.batch_inference import BatchInferenceRunner

runner = BatchInferenceRunner()

# Define inference function
async def classify_item(item: dict) -> dict:
    result = await classifier.classify_text(item["text"], item["id"])
    return {
        "id": item["id"],
        "class": result.predicted_class,
        "confidence": result.confidence
    }

# Run batch job
data = [{"id": "1", "text": "..."}, {"id": "2", "text": "..."}]

job = await runner.run_batch(
    job_id="batch_001",
    model_name="classifier",
    data=data,
    inference_fn=classify_item,
    batch_size=100
)

print(f"Job status: {job.status}")
print(f"Processed: {job.processed_items}/{job.total_items}")
```

### Job Status

```python
# Check job progress
status = runner.get_job_status("batch_001")
print(f"Status: {status.status}")
print(f"Progress: {status.processed_items}/{status.total_items}")
print(f"Failed: {status.failed_items}")
```

### Getting Results

```python
# Get results after completion
results = runner.get_results("batch_001")

for item in results["results"]:
    print(f"{item['input']['id']}: {item['output']['class']}")

# Check errors
for error in results["errors"]:
    print(f"Failed: {error['item']['id']} - {error['error']}")
```

## 4. Celery Task Processing

### Task Architecture

```
                   ┌─────────────────┐
                   │   FastAPI       │
                   │   (Producer)    │
                   └────────┬────────┘
                            │
                            ▼
                   ┌─────────────────┐
                   │     Redis       │
                   │  (Message Queue)│
                   └────────┬────────┘
                            │
         ┌──────────────────┼──────────────────┐
         │                  │                  │
┌────────▼────────┐ ┌───────▼───────┐ ┌───────▼───────┐
│  Worker 1       │ │  Worker 2     │ │  Worker 3     │
│  (Processing)   │ │  (Embeddings) │ │  (ML)         │
└─────────────────┘ └───────────────┘ └───────────────┘
```

### Task Definitions (`workers/tasks/`)

```python
# workers/tasks/process_document.py
from workers.celery_app import celery_app

@celery_app.task(bind=True, max_retries=3)
def process_document(self, document_id: str):
    try:
        # Processing logic
        asyncio.run(_process_document_async(document_id))
    except Exception as e:
        # Retry with exponential backoff
        raise self.retry(exc=e, countdown=60)
```

### Calling Tasks

```python
# From FastAPI endpoint
from workers.tasks.process_document import process_document

@app.post("/documents/upload")
async def upload(file: UploadFile):
    # Save document
    doc_id = save_document(file)
    
    # Queue processing (non-blocking)
    process_document.delay(doc_id)
    
    return {"id": doc_id, "status": "processing"}
```

### Task Queues

```python
# celery_app.py - Route tasks to queues
celery_app.conf.task_routes = {
    "workers.tasks.process_document.*": {"queue": "processing"},
    "workers.tasks.generate_embeddings.*": {"queue": "embeddings"},
    "workers.tasks.run_classification.*": {"queue": "ml"},
}
```

### Running Workers

```bash
# Start general worker
celery -A workers.celery_app worker --loglevel=info

# Start queue-specific worker
celery -A workers.celery_app worker -Q embeddings --loglevel=info

# Start multiple workers
celery -A workers.celery_app worker --concurrency=4
```

### Scheduled Tasks (Beat)

```python
# celery_app.py
celery_app.conf.beat_schedule = {
    "retry-failed-documents": {
        "task": "workers.tasks.process_document.retry_failed_documents",
        "schedule": crontab(minute=0),  # Every hour
    },
    "update-model-metrics": {
        "task": "workers.tasks.run_classification.update_model_metrics",
        "schedule": crontab(hour=3, minute=0),  # 3 AM daily
    }
}
```

```bash
# Start beat scheduler
celery -A workers.celery_app beat --loglevel=info
```

### Task Monitoring

```bash
# Flower - Celery monitoring UI
pip install flower
celery -A workers.celery_app flower
# Visit http://localhost:5555
```

## Best Practices

### 1. Idempotent Tasks

```python
@celery_app.task
def process_document(document_id: str):
    # Check if already processed
    if is_already_processed(document_id):
        return {"status": "already_done"}
    
    # Process...
```

### 2. Retry Logic

```python
@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    retry_backoff=True  # Exponential backoff
)
def risky_task(self, data):
    try:
        # ...
    except TemporaryError as e:
        raise self.retry(exc=e)
    except PermanentError as e:
        # Don't retry
        raise
```

### 3. Task Timeouts

```python
@celery_app.task(time_limit=300)  # 5 minute limit
def long_task():
    # ...
```

### 4. Result Handling

```python
# Store results
@celery_app.task(ignore_result=False)
def task_with_result():
    return {"processed": True}

# Get result
result = task_with_result.delay()
result.get(timeout=10)  # Wait up to 10 seconds
```

### 5. Error Handling

```python
@celery_app.task
def process_document(document_id: str):
    try:
        # Processing...
    except Exception as e:
        # Update document status
        mark_document_failed(document_id, str(e))
        raise  # Re-raise for Celery error tracking
```

## Workflow Example

### Complete Document Processing Flow

```python
# 1. Upload triggers processing
@app.post("/documents/upload")
async def upload(file: UploadFile):
    doc_id = await save_document(file)
    process_document.delay(doc_id)  # Queue task
    return {"id": doc_id}

# 2. Celery task processes document
@celery_app.task
def process_document(doc_id):
    # Parse document
    content = get_document_content(doc_id)
    parsed = parse_document(content)
    
    # Chain next tasks
    generate_embeddings.delay(doc_id, parsed.chunks)
    run_classification.delay(doc_id, parsed.text)
    detect_anomalies.delay(doc_id, parsed.text)

# 3. Monitor progress
@app.get("/documents/{doc_id}/status")
async def get_status(doc_id: str):
    doc = get_document(doc_id)
    return {"status": doc.status}

# 4. Log metrics
@celery_app.task
def run_classification(doc_id, text):
    start = time.time()
    result = classify(text)
    
    # Log to monitor
    monitor.log_prediction(
        model_name="classifier",
        prediction=result.predicted_class,
        latency_ms=(time.time() - start) * 1000
    )
    
    return result
```
