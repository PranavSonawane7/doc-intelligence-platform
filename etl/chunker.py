"""
Text Chunking Module

Splits documents into chunks suitable for embedding and retrieval.

Strategies:
- Fixed size with overlap
- Sentence-based
- Paragraph-based
- Semantic (using sentence boundaries)
"""

from dataclasses import dataclass
from typing import List, Optional
import re


@dataclass
class TextChunk:
    """Represents a chunk of text for embedding."""
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        self.word_count = len(self.content.split())
        self.char_count = len(self.content)


class TextChunker:
    """
    Intelligent text chunking for RAG applications.
    
    Supports multiple chunking strategies optimized for:
    - Embedding model token limits
    - Semantic coherence
    - Retrieval effectiveness
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100
    ):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size (smaller chunks are merged)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_text(
        self,
        text: str,
        strategy: str = "semantic",
        page_number: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Split text into chunks.
        
        Args:
            text: Full text to chunk
            strategy: Chunking strategy ('fixed', 'sentence', 'paragraph', 'semantic')
            page_number: Optional page number for metadata
            
        Returns:
            List of TextChunk objects
        """
        if not text or not text.strip():
            return []
        
        if strategy == "fixed":
            return self._chunk_fixed(text, page_number)
        elif strategy == "sentence":
            return self._chunk_by_sentence(text, page_number)
        elif strategy == "paragraph":
            return self._chunk_by_paragraph(text, page_number)
        elif strategy == "semantic":
            return self._chunk_semantic(text, page_number)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    
    def _chunk_fixed(
        self,
        text: str,
        page_number: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Fixed-size chunking with overlap.
        
        Simple but effective for most use cases.
        """
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If not at the end, try to break at a word boundary
            if end < len(text):
                # Look for space or newline to break at
                break_point = text.rfind(' ', start + self.min_chunk_size, end)
                if break_point == -1:
                    break_point = text.rfind('\n', start + self.min_chunk_size, end)
                if break_point > start:
                    end = break_point
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append(TextChunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    page_number=page_number
                ))
                chunk_index += 1
            
            # Move start with overlap
            start = end - self.chunk_overlap
            if start <= chunks[-1].start_char if chunks else 0:
                start = end
        
        return chunks
    
    def _chunk_by_sentence(
        self,
        text: str,
        page_number: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Chunk by sentences, grouping to reach target size.
        
        Maintains sentence boundaries for better coherence.
        """
        # Split into sentences
        sentences = self._split_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_start = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append(TextChunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_char=chunk_start,
                    end_char=chunk_start + len(chunk_text),
                    page_number=page_number
                ))
                chunk_index += 1
                
                # Start new chunk with overlap (last few sentences)
                overlap_sentences = current_chunk[-2:] if len(current_chunk) > 2 else []
                current_chunk = overlap_sentences + [sentence]
                chunk_start = chunk_start + len(chunk_text) - len(' '.join(overlap_sentences))
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Don't forget last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(TextChunk(
                content=chunk_text,
                chunk_index=chunk_index,
                start_char=chunk_start,
                end_char=chunk_start + len(chunk_text),
                page_number=page_number
            ))
        
        return chunks
    
    def _chunk_by_paragraph(
        self,
        text: str,
        page_number: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Chunk by paragraphs, respecting natural document structure.
        
        Best for documents with clear paragraph breaks.
        """
        # Split by double newlines (paragraph breaks)
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_start = 0
        chunk_index = 0
        text_pos = 0
        
        for para in paragraphs:
            para_length = len(para)
            
            # If single paragraph is too long, use sentence chunking
            if para_length > self.chunk_size:
                # Save current accumulated chunk first
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(TextChunk(
                        content=chunk_text,
                        chunk_index=chunk_index,
                        start_char=chunk_start,
                        end_char=text_pos,
                        page_number=page_number
                    ))
                    chunk_index += 1
                    current_chunk = []
                    current_length = 0
                
                # Chunk the long paragraph by sentences
                para_chunks = self._chunk_by_sentence(para, page_number)
                for pc in para_chunks:
                    pc.chunk_index = chunk_index
                    pc.start_char = text_pos + pc.start_char
                    pc.end_char = text_pos + pc.end_char
                    chunks.append(pc)
                    chunk_index += 1
                
                chunk_start = text_pos + para_length
            elif current_length + para_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(TextChunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_char=chunk_start,
                    end_char=text_pos,
                    page_number=page_number
                ))
                chunk_index += 1
                
                # Start new chunk
                current_chunk = [para]
                current_length = para_length
                chunk_start = text_pos
            else:
                current_chunk.append(para)
                current_length += para_length
            
            text_pos += para_length + 2  # +2 for paragraph separator
        
        # Save remaining chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(TextChunk(
                content=chunk_text,
                chunk_index=chunk_index,
                start_char=chunk_start,
                end_char=len(text),
                page_number=page_number
            ))
        
        return chunks
    
    def _chunk_semantic(
        self,
        text: str,
        page_number: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Semantic chunking that respects document structure.
        
        Combines paragraph and sentence strategies:
        1. First try to respect paragraph boundaries
        2. Fall back to sentence boundaries when paragraphs are too long
        3. Ensures overlap for context continuity
        """
        # Check for paragraph structure
        paragraphs = re.split(r'\n\s*\n', text)
        
        if len(paragraphs) > 1:
            return self._chunk_by_paragraph(text, page_number)
        else:
            # No clear paragraph structure, use sentence-based
            return self._chunk_by_sentence(text, page_number)
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Handles common abbreviations and edge cases.
        """
        # Common abbreviations that shouldn't end sentences
        abbrevs = ['Mr', 'Mrs', 'Dr', 'Prof', 'Sr', 'Jr', 'vs', 'etc', 'e.g', 'i.e']
        
        # Protect abbreviations
        for abbrev in abbrevs:
            text = text.replace(f'{abbrev}.', f'{abbrev}<DOT>')
        
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Restore abbreviations
        sentences = [s.replace('<DOT>', '.') for s in sentences]
        
        # Filter empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def merge_small_chunks(
        self,
        chunks: List[TextChunk]
    ) -> List[TextChunk]:
        """
        Merge chunks that are smaller than min_chunk_size.
        
        Useful for post-processing chunked documents.
        """
        if not chunks:
            return []
        
        merged = []
        current = chunks[0]
        
        for chunk in chunks[1:]:
            if current.char_count < self.min_chunk_size:
                # Merge with next chunk
                current = TextChunk(
                    content=current.content + '\n\n' + chunk.content,
                    chunk_index=current.chunk_index,
                    start_char=current.start_char,
                    end_char=chunk.end_char,
                    page_number=current.page_number,
                    metadata={**current.metadata, **chunk.metadata}
                )
            else:
                merged.append(current)
                current = chunk
        
        merged.append(current)
        
        # Re-index
        for i, chunk in enumerate(merged):
            chunk.chunk_index = i
        
        return merged
