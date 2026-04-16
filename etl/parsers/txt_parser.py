"""
Text File Parser

Extracts content from plain text files (.txt).

Features:
- Multiple encoding support
- Line-by-line processing
- Automatic encoding detection
"""

import time
from typing import List, Optional
import chardet

from etl.parsers.base import BaseParser, ParsedDocument, PageContent


class TextParser(BaseParser):
    """
    Parser for plain text files.
    
    Handles various text encodings with automatic detection.
    """
    
    supported_extensions = [".txt", ".text", ".md", ".markdown", ".rst"]
    
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse text file content.
        
        Args:
            content: File bytes
            filename: Original filename
            
        Returns:
            ParsedDocument with text content
        """
        start_time = time.time()
        
        # Detect encoding
        encoding = self._detect_encoding(content)
        
        # Decode content
        try:
            text = content.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            # Fallback to utf-8 with error handling
            text = content.decode('utf-8', errors='replace')
        
        # Clean the text
        text = self.clean_text(text)
        
        # Split into pages (by sections or fixed size)
        pages = self._split_into_pages(text)
        
        parse_time = int((time.time() - start_time) * 1000)
        
        # Determine file type from extension
        file_ext = filename.lower().split('.')[-1]
        
        return ParsedDocument(
            full_text=text,
            pages=pages,
            filename=filename,
            file_type=file_ext,
            file_size=len(content),
            page_count=len(pages),
            metadata={
                "encoding": encoding,
                "line_count": text.count('\n') + 1
            },
            parse_time_ms=parse_time
        )
    
    def _detect_encoding(self, content: bytes) -> str:
        """
        Detect file encoding using chardet.
        
        Returns detected encoding or 'utf-8' as default.
        """
        result = chardet.detect(content)
        encoding = result.get('encoding', 'utf-8')
        confidence = result.get('confidence', 0)
        
        # Use UTF-8 if confidence is low
        if confidence < 0.7 or encoding is None:
            return 'utf-8'
        
        return encoding
    
    def _split_into_pages(
        self,
        text: str,
        lines_per_page: int = 100
    ) -> List[PageContent]:
        """
        Split text into page-like chunks.
        
        Uses section headers if present, otherwise splits by line count.
        """
        pages = []
        lines = text.split('\n')
        
        # Check for section markers (headers)
        section_markers = ['#', '==', '--', '**']
        sections = []
        current_section = []
        
        for line in lines:
            is_header = any(line.strip().startswith(m) for m in section_markers)
            
            if is_header and current_section:
                sections.append('\n'.join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        
        if current_section:
            sections.append('\n'.join(current_section))
        
        # If sections found, use them as pages
        if len(sections) > 1:
            for i, section in enumerate(sections):
                if section.strip():
                    pages.append(PageContent(
                        page_number=i + 1,
                        content=section.strip(),
                        metadata={"type": "section"}
                    ))
        else:
            # Fall back to line-based splitting
            for i in range(0, len(lines), lines_per_page):
                chunk = '\n'.join(lines[i:i + lines_per_page])
                if chunk.strip():
                    pages.append(PageContent(
                        page_number=len(pages) + 1,
                        content=chunk.strip(),
                        metadata={"type": "chunk"}
                    ))
        
        return pages
