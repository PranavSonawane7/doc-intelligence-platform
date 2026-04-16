"""
Document Intelligence Platform - Main FastAPI Application

This is the entry point for the FastAPI application. It sets up:
- API routes for document upload, Q&A, and insights
- Database connection and lifecycle management
- CORS middleware for frontend access
- Health check endpoints
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.api.routes import documents, health, insights, qa
from app.services.database import init_db

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup: Initialize database tables
    await init_db()
    print(f"[STARTED] {settings.app_name} v{settings.app_version}")
    
    yield
    
    # Shutdown: Cleanup resources
    print("[SHUTDOWN] Application shutting down")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    description="""
    ## Document Intelligence Platform
    
    Upload any document, ask questions, get insights, detect anomalies, and auto-summarize.
    
    ### Features:
    - **Document Upload**: Support for PDF, Word, CSV, TXT, and Log files
    - **Q&A**: Ask questions about your documents using RAG
    - **Classification**: Automatic document categorization
    - **Anomaly Detection**: Find unusual patterns in your data
    - **Summarization**: Auto-generate document summaries
    
    Powered by ML and LLM (Bosch Azure OpenAI)
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(health.router, tags=["Health"])
app.include_router(documents.router, prefix="/api/v1/documents", tags=["Documents"])
app.include_router(qa.router, prefix="/api/v1/qa", tags=["Q&A"])
app.include_router(insights.router, prefix="/api/v1/insights", tags=["Insights"])


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health"
    }
