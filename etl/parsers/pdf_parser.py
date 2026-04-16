"""
PDF Parser

Extracts text content from PDF files using PyMuPDF (fitz).

Features:
- Full text extraction
- Page-by-page content
- Metadata extraction (title, author, dates)
- Table detection (basic)
"""

import time
from typing import List, Optional
import io

import fitz  # PyMuPDF

from etl.parsers.base import BaseParser, ParsedDocument, PageContent


class PDFParser(BaseParser):
    """
    Parser for PDF documents.
    
    Uses PyMuPDF for robust text extraction including:
    - Multi-column layouts
    - Headers and footers
    - Embedded fonts
    """
    
    supported_extensions = [".pdf"]
    
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse PDF content and extract text.
        
        Args:
            content: PDF file bytes
            filename: Original filename
            
        Returns:
            ParsedDocument with text and metadata
        """
        start_time = time.time()
        
        # Open PDF from bytes
        doc = fitz.open(stream=content, filetype="pdf")
        
        pages: List[PageContent] = []
        all_text_parts: List[str] = []
        
        try:
            # Extract text from each page
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text with layout preservation
                text = page.get_text("text")
                
                # Clean the text
                text = self.clean_text(text)
                
                if text:
                    pages.append(PageContent(
                        page_number=page_num + 1,
                        content=text,
                        metadata={
                            "width": page.rect.width,
                            "height": page.rect.height
                        }
                    ))
                    all_text_parts.append(text)
            
            # Combine all text
            full_text = "\n\n".join(all_text_parts)
            
            # Extract document metadata
            metadata = doc.metadata
            
            parse_time = int((time.time() - start_time) * 1000)
            
            return ParsedDocument(
                full_text=full_text,
                pages=pages,
                filename=filename,
                file_type="pdf",
                file_size=len(content),
                page_count=len(doc),
                title=metadata.get("title"),
                author=metadata.get("author"),
                metadata={
                    "producer": metadata.get("producer"),
                    "creator": metadata.get("creator"),
                    "subject": metadata.get("subject"),
                    "keywords": metadata.get("keywords")
                },
                parse_time_ms=parse_time
            )
            
        finally:
            doc.close()
    
    async def extract_tables(self, content: bytes) -> List[List[List[str]]]:
        """
        Extract tables from PDF (basic implementation).
        
        Returns list of tables, where each table is a list of rows,
        and each row is a list of cell values.
        """
        doc = fitz.open(stream=content, filetype="pdf")
        tables = []
        
        try:
            for page in doc:
                # Use fitz's built-in table finder if available
                # This is a simplified approach
                tabs = page.find_tables()
                for tab in tabs:
                    table_data = tab.extract()
                    if table_data:
                        tables.append(table_data)
        finally:
            doc.close()
        
        return tables
    
    async def extract_images(self, content: bytes) -> List[bytes]:
        """
        Extract images from PDF.
        
        Returns list of image bytes.
        """
        doc = fitz.open(stream=content, filetype="pdf")
        images = []
        
        try:
            for page in doc:
                image_list = page.get_images()
                for img_info in image_list:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    if base_image:
                        images.append(base_image["image"])
        finally:
            doc.close()
        
        return images
