# Document Intelligence Platform

> Upload any document, ask questions, get insights, detect anomalies, and auto-summarize - powered by ML and LLM.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)

## Features

- **Document Upload**: Support for PDF, Word (DOCX), CSV, Excel, TXT, and Log files
- **Q&A with RAG**: Ask questions about your documents using Retrieval-Augmented Generation
- **Document Classification**: Automatic categorization using BERT + scikit-learn
- **Anomaly Detection**: Find unusual patterns using Isolation Forest
- **Auto-Summarization**: Generate concise summaries of documents
- **Async Processing**: Background processing with Celery + Redis

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Backend** | FastAPI, Celery, Redis |
| **Database** | PostgreSQL, SQLAlchemy (async) |
| **Vector Store** | FAISS |
| **ML** | scikit-learn, sentence-transformers, PyTorch |
| **LLM** | Azure OpenAI, LangGraph |
| **Storage** | AWS S3 (production), Local (development) |
| **Frontend** | Streamlit |
| **Containerization** | Docker, Docker Compose |

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Streamlit UI  │────▶│   FastAPI       │────▶│   PostgreSQL    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                               │
                               ▼
                        ┌─────────────────┐
                        │  Redis/Celery   │
                        └─────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  Document       │  │  ML Models      │  │  Azure    │
│  Parsers (ETL)  │  │  (FAISS/sklearn)│  │  OpenAI         │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Azure OpenAI API key

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/doc-intelligence-platform.git
cd doc-intelligence-platform

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
```

### 2. Configure Environment

Edit `.env` file with your credentials:

```env
# Required: Azure OpenAI
AZURE_OPENAI_API_KEY=your_api_key_here
EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
CHAT_DEPLOYMENT_NAME=gpt-4

# Optional: AWS S3 (uses local storage if not configured)
AWS_ACCESS_KEY_ID=your_aws_key
AWS_SECRET_ACCESS_KEY=your_aws_secret
```

### 3. Run with Docker

```bash
# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f api
```

### 4. Access the Application

- **API Documentation**: http://localhost:8000/docs
- **Streamlit UI**: http://localhost:8501
- **Health Check**: http://localhost:8000/health

## Development Setup

### Local Development (without Docker)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
.\venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Start PostgreSQL and Redis (or use Docker)
docker-compose up -d postgres redis

# Run FastAPI
uvicorn app.main:app --reload

# Run Celery worker (separate terminal)
celery -A workers.celery_app worker --loglevel=info

# Run Streamlit (separate terminal)
streamlit run ui/app.py
```

## API Endpoints

### Documents

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/documents/upload` | Upload a document |
| GET | `/api/v1/documents/` | List all documents |
| GET | `/api/v1/documents/{id}` | Get document details |
| DELETE | `/api/v1/documents/{id}` | Delete a document |
| POST | `/api/v1/documents/{id}/reprocess` | Re-trigger processing |

### Q&A

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/qa/ask` | Ask a question |
| POST | `/api/v1/qa/summarize/{id}` | Summarize a document |
| GET | `/api/v1/qa/history` | Get query history |

### Insights

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/insights/classification/{id}` | Get classification |
| GET | `/api/v1/insights/anomalies/{id}` | Get anomaly results |
| GET | `/api/v1/insights/document/{id}` | Get all insights |
| GET | `/api/v1/insights/stats` | System statistics |

## Project Structure

```
doc-intelligence-platform/
├── app/                    # FastAPI application
│   ├── api/routes/         # API endpoints
│   ├── models/             # Pydantic & SQLAlchemy models
│   └── services/           # Business logic
├── ml/                     # ML components
│   ├── document_classifier/
│   ├── anomaly_detector/
│   └── embeddings/
├── llm/                    # LLM & RAG components
│   ├── client.py
│   ├── rag_pipeline.py
│   └── agents/
├── etl/                    # Document processing
│   ├── parsers/
│   └── chunker.py
├── workers/                # Celery tasks
├── ui/                     # Streamlit frontend
├── mlops/                  # MLOps components
├── tests/                  # Test suite
└── docs/                   # Documentation
```

## ML Models

### Document Classifier

- **Algorithm**: BERT embeddings + Logistic Regression
- **Categories**: Report, Invoice, Contract, Email, Legal, Technical, Other
- **Training**: Fine-tuned on document dataset

### Anomaly Detector

- **Algorithm**: Isolation Forest
- **Use Cases**: Unusual log patterns, outlier detection in data
- **Output**: Anomaly score (-1 to 1)

### Embedding Generator

- **Model**: Azure OpenAI text-embedding-ada-002
- **Dimension**: 1536
- **Storage**: FAISS index




