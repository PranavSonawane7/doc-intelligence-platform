"""
Document Summarizer

Generates summaries of documents using LLM:
- Extractive: Key sentences
- Abstractive: Rewritten summary
- Multi-level: Short, medium, detailed
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

from llm.bosch_client import BoschOpenAIClient
from app.config import get_settings

settings = get_settings()


class SummaryLength(Enum):
    """Summary length options."""
    SHORT = "short"      # ~50 words
    MEDIUM = "medium"    # ~150 words
    DETAILED = "detailed"  # ~300 words


@dataclass
class Summary:
    """Document summary result."""
    text: str
    length: SummaryLength
    word_count: int
    key_points: List[str]
    document_id: str


class DocumentSummarizer:
    """
    Document summarization using LLM.
    
    Features:
    - Multiple length options
    - Key point extraction
    - Chunk-based summarization for long documents
    """
    
    PROMPTS = {
        SummaryLength.SHORT: """Summarize the following document in approximately 50 words. 
Focus on the main point only.

Document:
{text}

Summary:""",
        
        SummaryLength.MEDIUM: """Summarize the following document in approximately 150 words.
Include the main points and key details.

Document:
{text}

Summary:""",
        
        SummaryLength.DETAILED: """Provide a detailed summary of the following document in approximately 300 words.
Include all important points, key findings, and relevant details.

Document:
{text}

Summary:"""
    }
    
    KEY_POINTS_PROMPT = """Extract 3-5 key points from the following document.
Format as a numbered list.

Document:
{text}

Key Points:"""
    
    def __init__(self, llm_client: Optional[BoschOpenAIClient] = None):
        """Initialize summarizer."""
        self.llm_client = llm_client or BoschOpenAIClient()
    
    async def summarize(
        self,
        text: str,
        document_id: str,
        length: SummaryLength = SummaryLength.MEDIUM,
        extract_key_points: bool = True
    ) -> Summary:
        """
        Generate summary for a document.
        
        Args:
            text: Document text content
            document_id: Document identifier
            length: Desired summary length
            extract_key_points: Whether to extract key points
            
        Returns:
            Summary object
        """
        # Handle long documents by chunking
        if len(text) > 15000:  # ~4000 tokens
            text = self._prepare_long_document(text)
        
        # Generate summary
        prompt = self.PROMPTS[length].format(text=text)
        
        response = await self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        
        summary_text = response.content.strip()
        
        # Extract key points if requested
        key_points = []
        if extract_key_points:
            key_points = await self._extract_key_points(text)
        
        return Summary(
            text=summary_text,
            length=length,
            word_count=len(summary_text.split()),
            key_points=key_points,
            document_id=document_id
        )
    
    async def _extract_key_points(self, text: str) -> List[str]:
        """Extract key points from document."""
        # Truncate if needed
        if len(text) > 15000:
            text = text[:15000] + "..."
        
        prompt = self.KEY_POINTS_PROMPT.format(text=text)
        
        response = await self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300
        )
        
        # Parse numbered list
        lines = response.content.strip().split('\n')
        key_points = []
        
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering
                point = line.lstrip('0123456789.-) ').strip()
                if point:
                    key_points.append(point)
        
        return key_points[:5]  # Max 5 points
    
    def _prepare_long_document(self, text: str, max_chars: int = 15000) -> str:
        """
        Prepare long document for summarization.
        
        Strategy: Take beginning, middle, and end portions.
        """
        if len(text) <= max_chars:
            return text
        
        chunk_size = max_chars // 3
        
        beginning = text[:chunk_size]
        middle_start = len(text) // 2 - chunk_size // 2
        middle = text[middle_start:middle_start + chunk_size]
        end = text[-chunk_size:]
        
        return f"{beginning}\n\n[...]\n\n{middle}\n\n[...]\n\n{end}"
    
    async def summarize_chunks(
        self,
        chunks: List[str],
        document_id: str,
        length: SummaryLength = SummaryLength.MEDIUM
    ) -> Summary:
        """
        Summarize document from chunks (hierarchical summarization).
        
        For very long documents:
        1. Summarize each chunk
        2. Combine chunk summaries
        3. Generate final summary
        """
        if len(chunks) <= 3:
            # Few chunks - summarize directly
            combined = "\n\n".join(chunks)
            return await self.summarize(combined, document_id, length)
        
        # Many chunks - hierarchical approach
        chunk_summaries = []
        
        for chunk in chunks:
            mini_summary = await self.summarize(
                chunk, document_id, SummaryLength.SHORT, extract_key_points=False
            )
            chunk_summaries.append(mini_summary.text)
        
        # Combine and create final summary
        combined_summaries = "\n\n".join(chunk_summaries)
        return await self.summarize(combined_summaries, document_id, length)
