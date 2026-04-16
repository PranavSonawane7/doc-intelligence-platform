"""
Document Processing Pipeline

Orchestrates the complete document processing workflow:
1. Parse document based on file type
2. Chunk text for embeddings
3. Extract metadata
4. Prepare for ML processing
"""

import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from etl.parsers import (
    BaseParser,
    ParsedDocument,
    PDFParser,
    DocxParser,
    CSVParser,
    TextParser,
    LogParser
)
from etl.chunker import TextChunker, TextChunk


@dataclass
class ProcessedDocument:
    """
    Complete processed document ready for ML pipeline.
    
    Contains:
    - Original document metadata
    - Parsed text content
    - Chunks for embedding
    - Extracted features
    """
    # Document info
    document_id: str
    filename: str
    file_type: str
    file_size: int
    
    # Content
    full_text: str
    chunks: List[TextChunk]
    
    # Statistics
    word_count: int
    char_count: int
    chunk_count: int
    page_count: int
    
    # Metadata
    title: Optional[str] = None
    author: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Processing info
    parse_time_ms: int = 0
    chunk_time_ms: int = 0
    total_time_ms: int = 0


class DocumentProcessor:
    """
    Main document processing pipeline.
    
    Handles:
    - File type detection and routing
    - Text extraction
    - Chunking
    - Metadata extraction
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        chunk_strategy: str = "semantic"
    ):
        """
        Initialize the processor.
        
        Args:
            chunk_size: Target chunk size for embeddings
            chunk_overlap: Overlap between chunks
            chunk_strategy: Chunking strategy to use
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy
        
        # Initialize parsers
        self.parsers: Dict[str, BaseParser] = {
            ".pdf": PDFParser(),
            ".docx": DocxParser(),
            ".doc": DocxParser(),
            ".csv": CSVParser(),
            ".xlsx": CSVParser(),
            ".xls": CSVParser(),
            ".txt": TextParser(),
            ".text": TextParser(),
            ".md": TextParser(),
            ".log": LogParser(),
            ".logs": LogParser()
        }
        
        # Initialize chunker
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    async def process(
        self,
        content: bytes,
        filename: str,
        document_id: str
    ) -> ProcessedDocument:
        """
        Process a document through the complete pipeline.
        
        Args:
            content: Raw file bytes
            filename: Original filename
            document_id: Unique document identifier
            
        Returns:
            ProcessedDocument ready for ML pipeline
        """
        start_time = time.time()
        
        # Get file extension
        file_ext = self._get_extension(filename)
        
        # Get appropriate parser
        parser = self._get_parser(file_ext)
        
        # Parse document
        parse_start = time.time()
        parsed = await parser.parse(content, filename)
        parse_time = int((time.time() - parse_start) * 1000)
        
        # Chunk the text
        chunk_start = time.time()
        chunks = self._chunk_document(parsed)
        chunk_time = int((time.time() - chunk_start) * 1000)
        
        total_time = int((time.time() - start_time) * 1000)
        
        return ProcessedDocument(
            document_id=document_id,
            filename=filename,
            file_type=file_ext.lstrip('.'),
            file_size=len(content),
            full_text=parsed.full_text,
            chunks=chunks,
            word_count=parsed.word_count,
            char_count=parsed.char_count,
            chunk_count=len(chunks),
            page_count=parsed.page_count,
            title=parsed.title,
            author=parsed.author,
            metadata=parsed.metadata,
            parse_time_ms=parse_time,
            chunk_time_ms=chunk_time,
            total_time_ms=total_time
        )
    
    def _get_extension(self, filename: str) -> str:
        """Extract file extension from filename."""
        if '.' not in filename:
            raise ValueError(f"Cannot determine file type: {filename}")
        
        return '.' + filename.lower().split('.')[-1]
    
    def _get_parser(self, file_ext: str) -> BaseParser:
        """Get parser for file extension."""
        parser = self.parsers.get(file_ext)
        
        if not parser:
            # Try text parser as fallback
            if file_ext in ['.json', '.xml', '.html', '.yml', '.yaml']:
                return self.parsers['.txt']
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        return parser
    
    def _chunk_document(self, parsed: ParsedDocument) -> List[TextChunk]:
        """
        Chunk parsed document.
        
        If document has pages, chunk each page separately to preserve
        page references. Otherwise, chunk the full text.
        """
        all_chunks = []
        
        if parsed.pages:
            # Chunk each page separately
            for page in parsed.pages:
                page_chunks = self.chunker.chunk_text(
                    page.content,
                    strategy=self.chunk_strategy,
                    page_number=page.page_number
                )
                all_chunks.extend(page_chunks)
        else:
            # Chunk full text
            all_chunks = self.chunker.chunk_text(
                parsed.full_text,
                strategy=self.chunk_strategy
            )
        
        # Re-index chunks globally
        for i, chunk in enumerate(all_chunks):
            chunk.chunk_index = i
        
        # Merge small chunks
        all_chunks = self.chunker.merge_small_chunks(all_chunks)
        
        return all_chunks
    
    async def process_batch(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[ProcessedDocument]:
        """
        Process multiple documents.
        
        Args:
            documents: List of dicts with 'content', 'filename', 'document_id'
            
        Returns:
            List of ProcessedDocument objects
        """
        results = []
        
        for doc in documents:
            try:
                processed = await self.process(
                    content=doc['content'],
                    filename=doc['filename'],
                    document_id=doc['document_id']
                )
                results.append(processed)
            except Exception as e:
                # Log error but continue processing
                print(f"Error processing {doc['filename']}: {e}")
        
        return results
    
    def get_supported_extensions(self) -> List[str]:
        """Get list of supported file extensions."""
        return list(self.parsers.keys())
    
    def supports_file(self, filename: str) -> bool:
        """Check if file type is supported."""
        try:
            ext = self._get_extension(filename)
            return ext in self.parsers
        except ValueError:
            return False
