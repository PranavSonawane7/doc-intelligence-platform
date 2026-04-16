# Document Intelligence Platform - Architecture Guide

## Overview

This document explains the overall architecture of the Document Intelligence Platform - a production-ready AI system for document processing, Q&A, classification, and anomaly detection.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACE                                   │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                     Streamlit Dashboard (Port 8501)                     │ │
│  │   - Document Upload    - Q&A Chat    - Insights Dashboard               │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              API LAYER                                        │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                      FastAPI Server (Port 8000)                         │ │
│  │   - REST API           - Swagger Docs      - Health Checks              │ │
│  │   - /api/v1/documents  - /api/v1/qa        - /api/v1/insights           │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │                     │                    │
                ▼                     ▼                    ▼
┌───────────────────┐   ┌───────────────────┐   ┌───────────────────────────┐
│   PostgreSQL      │   │      Redis        │   │     Celery Workers        │
│   (Metadata)      │   │   (Task Queue)    │   │   (Async Processing)      │
│   - Documents     │   │   - Job Queue     │   │   - Parse Documents       │
│   - Chunks        │   │   - Results       │   │   - Generate Embeddings   │
│   - Queries       │   │   - Cache         │   │   - Run Classification    │
└───────────────────┘   └───────────────────┘   └───────────────────────────┘
                                                            │
                                                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              ML/AI LAYER                                      │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐           │
│  │  ETL Pipeline    │  │   ML Models      │  │   LLM/RAG        │           │
│  │  - PDF Parser    │  │  - Classifier    │  │  - Bosch OpenAI  │           │
│  │  - Word Parser   │  │  - Anomaly Det.  │  │  - RAG Pipeline  │           │
│  │  - CSV Parser    │  │  - Embeddings    │  │  - LangGraph     │           │
│  │  - Text Chunker  │  │  - FAISS Store   │  │  - Summarizer    │           │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           STORAGE LAYER                                       │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐           │
│  │   AWS S3         │  │   FAISS Index    │  │   Local Storage  │           │
│  │   (Documents)    │  │   (Vectors)      │  │   (Dev Mode)     │           │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Breakdown

### 1. Frontend Layer (Streamlit)

**Location:** `ui/`

**Purpose:** Provides a user-friendly interface for interacting with the platform.

**Why Streamlit?**
- Rapid development for ML applications
- Built-in support for charts, file uploads, chat interfaces
- Great for demos and portfolios
- No JavaScript/HTML knowledge required

**Pages:**
- `app.py` - Main entry point with navigation
- `pages/upload.py` - Document upload with drag-and-drop
- `pages/qa.py` - Chat interface for Q&A
- `pages/documents.py` - Document browser and management
- `pages/insights.py` - Analytics dashboard

### 2. API Layer (FastAPI)

**Location:** `app/`

**Purpose:** RESTful API for all operations, connects UI to backend services.

**Why FastAPI?**
- Async support for high performance
- Automatic OpenAPI documentation
- Type hints with Pydantic validation
- Modern Python with great DX

**Key Components:**
```
app/
├── main.py              # Application entry, CORS, lifespan
├── config.py            # Environment configuration
├── api/
│   ├── routes/          # API endpoints
│   │   ├── documents.py # CRUD operations
│   │   ├── qa.py        # Q&A endpoints
│   │   ├── insights.py  # Analytics
│   │   └── health.py    # Health checks
│   └── dependencies.py  # Dependency injection
├── models/              # Pydantic + SQLAlchemy
└── services/            # Business logic
```

### 3. Data Layer

**PostgreSQL** - Relational database for:
- Document metadata (filename, status, classification)
- Text chunks with references
- Query history
- User data (if added later)

**Redis** - In-memory store for:
- Celery task queue
- Task results
- Session cache
- Rate limiting

**FAISS** - Vector database for:
- Document embeddings
- Semantic similarity search
- Fast approximate nearest neighbor

**S3/Local Storage** - File storage for:
- Original documents
- Processed files

### 4. Processing Layer (Celery)

**Location:** `workers/`

**Purpose:** Async task processing for heavy operations.

**Why Celery?**
- Distributed task queue
- Retry mechanisms
- Scheduled tasks (beat)
- Monitoring support

**Tasks:**
- `process_document` - Full processing pipeline
- `generate_embeddings` - Vector generation
- `run_classification` - Document categorization
- `detect_anomalies` - Anomaly detection

### 5. ML Layer

**Location:** `ml/`

**Components:**

**Embedding Generator** (`embeddings/generator.py`)
- Uses Bosch Azure OpenAI for production
- Falls back to sentence-transformers locally
- Batch processing for efficiency

**FAISS Store** (`embeddings/faiss_store.py`)
- Stores document vectors
- Provides similarity search
- Persistence to disk

**Document Classifier** (`document_classifier/`)
- BERT embeddings + Logistic Regression
- Categories: report, invoice, contract, etc.
- Easy to retrain and version

**Anomaly Detector** (`anomaly_detector/`)
- Isolation Forest algorithm
- Detects unusual documents
- Works without labeled data

### 6. LLM Layer

**Location:** `llm/`

**Components:**

**Bosch OpenAI Client** (`bosch_client.py`)
- Handles authentication
- Embedding generation
- Chat completions
- Streaming support

**RAG Pipeline** (`rag_pipeline.py`)
- Query embedding
- FAISS retrieval
- Context building
- LLM generation

**Q&A Agent** (`agents/qa_agent.py`)
- LangGraph-based agent
- Multi-turn conversations
- Follow-up question handling

**Summarizer** (`summarizer.py`)
- Document summarization
- Multiple length options
- Key point extraction

### 7. ETL Layer

**Location:** `etl/`

**Parsers:**
- `pdf_parser.py` - PyMuPDF for PDFs
- `docx_parser.py` - python-docx for Word
- `csv_parser.py` - pandas for CSV/Excel
- `txt_parser.py` - Plain text handling
- `log_parser.py` - Log file patterns

**Chunking** (`chunker.py`)
- Semantic chunking
- Sentence-based splitting
- Paragraph preservation
- Overlap for context

### 8. MLOps Layer

**Location:** `mlops/`

**Model Registry** - Version control for models
**Monitoring** - Performance tracking
**Batch Inference** - Large-scale predictions

## Data Flow

### Document Upload Flow

```
1. User uploads file via Streamlit
2. Streamlit sends to FastAPI /documents/upload
3. FastAPI:
   - Validates file type and size
   - Saves to S3/local storage
   - Creates database record
   - Queues Celery task
4. Celery worker:
   - Parses document (ETL)
   - Chunks text
   - Generates embeddings
   - Stores in FAISS
   - Runs classification
   - Runs anomaly detection
   - Updates database
5. Document ready for Q&A
```

### Q&A Flow

```
1. User asks question via Streamlit chat
2. Streamlit sends to FastAPI /qa/ask
3. FastAPI:
   - Generates query embedding
   - Searches FAISS for relevant chunks
   - Builds context from chunks
   - Calls LLM via RAG pipeline
   - Returns answer with sources
4. Streamlit displays answer and citations
```

## Configuration

All configuration is environment-based:

```env
# Azure OpenAI (Bosch)
AZURE_OPENAI_API_KEY=your_key
EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
CHAT_DEPLOYMENT_NAME=gpt-4

# Database
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db

# Redis
REDIS_URL=redis://localhost:6379/0

# Storage
AWS_S3_BUCKET=your-bucket
LOCAL_STORAGE_PATH=./storage
```

## Scaling Considerations

1. **Horizontal Scaling:**
   - Multiple FastAPI instances behind load balancer
   - Multiple Celery workers
   - Read replicas for PostgreSQL

2. **Vertical Scaling:**
   - Larger FAISS index types (IVF, HNSW)
   - GPU support for embeddings

3. **Cloud Deployment:**
   - AWS ECS/EKS for containers
   - RDS for PostgreSQL
   - ElastiCache for Redis
   - S3 for documents

## Security

1. **API Security:**
   - CORS configuration
   - Rate limiting
   - API key authentication (can be added)

2. **Data Security:**
   - Environment variables for secrets
   - S3 bucket policies
   - Database access control

3. **LLM Security:**
   - Prompt injection prevention
   - Output sanitization
   - Token limits
