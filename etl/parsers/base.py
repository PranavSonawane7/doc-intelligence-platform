"""
Base Parser Interface

Defines the common interface and data structures for all document parsers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime


@dataclass
class PageContent:
    """Represents content from a single page/section."""
    page_number: int
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """
    Standardized output from document parsing.
    
    All parsers return this structure for consistency downstream.
    """
    # Content
    full_text: str
    pages: List[PageContent] = field(default_factory=list)
    
    # Metadata
    filename: str = ""
    file_type: str = ""
    file_size: int = 0
    
    # Statistics
    word_count: int = 0
    char_count: int = 0
    page_count: int = 0
    
    # Extracted metadata (from document properties)
    title: Optional[str] = None
    author: Optional[str] = None
    created_date: Optional[datetime] = None
    modified_date: Optional[datetime] = None
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Parsing info
    parse_time_ms: int = 0
    parser_version: str = "1.0.0"
    
    def __post_init__(self):
        """Calculate statistics after initialization."""
        if self.full_text and self.word_count == 0:
            self.word_count = len(self.full_text.split())
        if self.full_text and self.char_count == 0:
            self.char_count = len(self.full_text)
        if self.pages and self.page_count == 0:
            self.page_count = len(self.pages)


class BaseParser(ABC):
    """
    Abstract base class for document parsers.
    
    All parsers must implement the parse method.
    """
    
    # File extensions this parser supports
    supported_extensions: List[str] = []
    
    @abstractmethod
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse document content and extract text.
        
        Args:
            content: Raw file bytes
            filename: Original filename (for metadata)
            
        Returns:
            ParsedDocument with extracted text and metadata
        """
        pass
    
    @classmethod
    def supports(cls, filename: str) -> bool:
        """Check if this parser supports the given file."""
        ext = filename.lower().split('.')[-1]
        return f".{ext}" in cls.supported_extensions
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize extracted text."""
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters except newlines
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Remove excessive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
