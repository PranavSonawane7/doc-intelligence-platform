"""
Celery Application Configuration

Sets up Celery with Redis as broker and result backend.
Configures task queues, schedules, and worker settings.
"""

from celery import Celery
from celery.schedules import crontab

from app.config import get_settings

settings = get_settings()

# Create Celery app
celery_app = Celery(
    "docai_workers",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "workers.tasks.process_document",
        "workers.tasks.generate_embeddings",
        "workers.tasks.run_classification",
        "workers.tasks.detect_anomalies"
    ]
)

# Celery configuration
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    
    # Task execution
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    
    # Result backend
    result_expires=86400,  # 24 hours
    
    # Task routes (optional - for multiple queues)
    task_routes={
        "workers.tasks.process_document.*": {"queue": "processing"},
        "workers.tasks.generate_embeddings.*": {"queue": "embeddings"},
        "workers.tasks.run_classification.*": {"queue": "ml"},
        "workers.tasks.detect_anomalies.*": {"queue": "ml"},
    },
    
    # Default queue
    task_default_queue="default",
    
    # Retry settings
    task_annotations={
        "*": {
            "rate_limit": "10/s",
            "max_retries": 3,
            "default_retry_delay": 60
        }
    }
)

# Beat schedule (periodic tasks)
celery_app.conf.beat_schedule = {
    # Retry failed documents every hour
    "retry-failed-documents": {
        "task": "workers.tasks.process_document.retry_failed_documents",
        "schedule": crontab(minute=0),  # Every hour
    },
    # Clean up old results daily
    "cleanup-old-results": {
        "task": "workers.tasks.process_document.cleanup_old_results",
        "schedule": crontab(hour=2, minute=0),  # 2 AM daily
    },
    # Update model metrics daily
    "update-model-metrics": {
        "task": "workers.tasks.run_classification.update_model_metrics",
        "schedule": crontab(hour=3, minute=0),  # 3 AM daily
    }
}


if __name__ == "__main__":
    celery_app.start()
