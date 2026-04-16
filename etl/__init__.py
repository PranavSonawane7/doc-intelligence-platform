"""
ETL Module - Document Processing Pipeline

This module handles:
- Document parsing (PDF, Word, CSV, TXT, Log)
- Text chunking for embeddings
- Pipeline orchestration
"""

from etl.pipeline import DocumentProcessor
from etl.chunker import TextChunker

__all__ = ["DocumentProcessor", "TextChunker"]
