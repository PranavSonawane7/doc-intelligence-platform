# Deployment Guide

## Local Development

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- PostgreSQL client (optional)
- Bosch Azure OpenAI API key

### Quick Start

```bash
# 1. Clone and enter directory
cd doc-intelligence-platform

# 2. Create environment file
cp .env.example .env

# 3. Edit .env with your API keys
# AZURE_OPENAI_API_KEY=your_key_here

# 4. Start all services
docker-compose up -d

# 5. Check status
docker-compose ps

# 6. View logs
docker-compose logs -f api
```

### Services

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI backend |
| UI | 8501 | Streamlit frontend |
| PostgreSQL | 5432 | Database |
| Redis | 6379 | Task queue |

### URLs

- **API Docs**: http://localhost:8000/docs
- **Streamlit UI**: http://localhost:8501
- **Health Check**: http://localhost:8000/health

## Development Without Docker

### 1. Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start Infrastructure

```bash
# Start only PostgreSQL and Redis
docker-compose up -d postgres redis
```

### 3. Run FastAPI

```bash
# Development mode with auto-reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Run Celery Worker

```bash
# In separate terminal
celery -A workers.celery_app worker --loglevel=info
```

### 5. Run Streamlit

```bash
# In separate terminal
streamlit run ui/app.py
```

## AWS Deployment

### Architecture

```
                   ┌─────────────────────┐
                   │   Route 53 (DNS)    │
                   └──────────┬──────────┘
                              │
                   ┌──────────▼──────────┐
                   │   CloudFront (CDN)  │
                   └──────────┬──────────┘
                              │
                   ┌──────────▼──────────┐
                   │ Application Load    │
                   │ Balancer (ALB)      │
                   └──────────┬──────────┘
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
┌────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
│   ECS Service   │ │   ECS Service   │ │   ECS Service   │
│   (FastAPI)     │ │   (Celery)      │ │   (Streamlit)   │
└────────┬────────┘ └────────┬────────┘ └─────────────────┘
         │                    │
         │    ┌───────────────┼───────────────┐
         │    │               │               │
    ┌────▼────▼────┐  ┌───────▼───────┐  ┌───▼───┐
    │   RDS        │  │ ElastiCache   │  │  S3   │
    │ (PostgreSQL) │  │ (Redis)       │  │       │
    └──────────────┘  └───────────────┘  └───────┘
```

### AWS Services

| Component | AWS Service | Purpose |
|-----------|-------------|---------|
| Containers | ECS Fargate | Run Docker containers |
| Load Balancer | ALB | Distribute traffic |
| Database | RDS PostgreSQL | Managed database |
| Cache/Queue | ElastiCache Redis | Task queue, caching |
| Storage | S3 | Document storage |
| DNS | Route 53 | Domain management |
| CDN | CloudFront | Static assets |
| Secrets | Secrets Manager | API keys |

### Deployment Steps

#### 1. Create ECR Repositories

```bash
# Create repositories for each service
aws ecr create-repository --repository-name docai-api
aws ecr create-repository --repository-name docai-celery
aws ecr create-repository --repository-name docai-ui
```

#### 2. Build and Push Images

```bash
# Login to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin $AWS_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com

# Build and tag
docker build -t docai-api .
docker tag docai-api:latest $AWS_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/docai-api:latest

# Push
docker push $AWS_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/docai-api:latest
```

#### 3. Create RDS Instance

```bash
aws rds create-db-instance \
    --db-instance-identifier docai-db \
    --db-instance-class db.t3.medium \
    --engine postgres \
    --master-username docai_user \
    --master-user-password $DB_PASSWORD \
    --allocated-storage 20
```

#### 4. Create ElastiCache

```bash
aws elasticache create-cache-cluster \
    --cache-cluster-id docai-redis \
    --cache-node-type cache.t3.micro \
    --engine redis \
    --num-cache-nodes 1
```

#### 5. Create S3 Bucket

```bash
aws s3 mb s3://docai-documents-$AWS_ACCOUNT

# Enable versioning
aws s3api put-bucket-versioning \
    --bucket docai-documents-$AWS_ACCOUNT \
    --versioning-configuration Status=Enabled
```

#### 6. Create ECS Task Definitions

```json
// task-definition-api.json
{
  "family": "docai-api",
  "containerDefinitions": [{
    "name": "api",
    "image": "$AWS_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/docai-api:latest",
    "portMappings": [{
      "containerPort": 8000,
      "protocol": "tcp"
    }],
    "environment": [
      {"name": "DATABASE_URL", "value": "postgresql://..."},
      {"name": "REDIS_URL", "value": "redis://..."}
    ],
    "secrets": [{
      "name": "AZURE_OPENAI_API_KEY",
      "valueFrom": "arn:aws:secretsmanager:..."
    }],
    "logConfiguration": {
      "logDriver": "awslogs",
      "options": {
        "awslogs-group": "/ecs/docai-api",
        "awslogs-region": "$AWS_REGION"
      }
    }
  }],
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "256",
  "memory": "512"
}
```

#### 7. Create ECS Service

```bash
aws ecs create-service \
    --cluster docai-cluster \
    --service-name docai-api \
    --task-definition docai-api \
    --desired-count 2 \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx]}"
```

### Infrastructure as Code (Terraform)

```hcl
# main.tf
provider "aws" {
  region = var.aws_region
}

module "vpc" {
  source = "./modules/vpc"
}

module "rds" {
  source = "./modules/rds"
  vpc_id = module.vpc.vpc_id
}

module "ecs" {
  source = "./modules/ecs"
  vpc_id = module.vpc.vpc_id
}

module "s3" {
  source = "./modules/s3"
}
```

## Environment Configuration

### Production Settings

```env
# .env.production
DEBUG=false
SECRET_KEY=<strong-random-key>

# Database
DATABASE_URL=postgresql+asyncpg://user:pass@rds-endpoint:5432/docai

# Redis
REDIS_URL=redis://elasticache-endpoint:6379/0

# S3
AWS_S3_BUCKET=docai-documents-production
AWS_REGION=eu-central-1

# Azure OpenAI
AZURE_OPENAI_API_KEY=<from-secrets-manager>
```

### Security Groups

```
# API Security Group
Inbound:
  - Port 8000 from ALB
  - Port 22 from bastion (optional)

Outbound:
  - All traffic to VPC
  - HTTPS to internet (OpenAI API)

# Database Security Group
Inbound:
  - Port 5432 from API SG

# Redis Security Group
Inbound:
  - Port 6379 from API SG
  - Port 6379 from Celery SG
```

## Monitoring

### CloudWatch Metrics

```bash
# Create dashboard
aws cloudwatch put-dashboard \
    --dashboard-name docai-dashboard \
    --dashboard-body file://dashboard.json
```

### Key Metrics

| Metric | Alert Threshold |
|--------|-----------------|
| API Response Time | > 2 seconds |
| Error Rate | > 5% |
| CPU Utilization | > 80% |
| Memory Utilization | > 80% |
| Queue Length | > 100 tasks |

### Logging

```python
# Structured logging
import structlog

logger = structlog.get_logger()
logger.info("document_processed", 
    document_id=doc_id,
    processing_time_ms=time_ms
)
```

## Scaling

### Auto Scaling

```json
{
  "TargetValue": 70.0,
  "PredefinedMetricSpecification": {
    "PredefinedMetricType": "ECSServiceAverageCPUUtilization"
  },
  "ScaleOutCooldown": 60,
  "ScaleInCooldown": 60
}
```

### Manual Scaling

```bash
# Scale API service
aws ecs update-service \
    --cluster docai-cluster \
    --service docai-api \
    --desired-count 4

# Scale Celery workers
aws ecs update-service \
    --cluster docai-cluster \
    --service docai-celery \
    --desired-count 8
```

## CI/CD Pipeline

### GitHub Actions

```yaml
# .github/workflows/deploy.yml
name: Deploy

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Configure AWS
        uses: aws-actions/configure-aws-credentials@v1
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: eu-central-1
      
      - name: Build and push
        run: |
          docker build -t docai-api .
          docker push $ECR_REPO/docai-api:$GITHUB_SHA
      
      - name: Deploy to ECS
        run: |
          aws ecs update-service \
            --cluster docai-cluster \
            --service docai-api \
            --force-new-deployment
```

## Backup and Recovery

### Database Backup

```bash
# Enable automated backups (RDS)
aws rds modify-db-instance \
    --db-instance-identifier docai-db \
    --backup-retention-period 7

# Manual snapshot
aws rds create-db-snapshot \
    --db-instance-identifier docai-db \
    --db-snapshot-identifier docai-backup-$(date +%Y%m%d)
```

### S3 Versioning

```bash
# Already enabled - restore previous version
aws s3api get-object \
    --bucket docai-documents \
    --key documents/abc123/doc.pdf \
    --version-id <version-id> \
    restored-doc.pdf
```

### FAISS Index Backup

```bash
# Backup to S3
aws s3 cp ./storage/faiss_index s3://docai-backups/faiss/ --recursive

# Restore
aws s3 cp s3://docai-backups/faiss/ ./storage/faiss_index --recursive
```
