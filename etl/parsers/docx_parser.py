"""
Word Document Parser

Extracts text content from Microsoft Word (.docx) files using python-docx.

Features:
- Paragraph text extraction
- Table content extraction
- Header/footer extraction
- Document properties
"""

import time
from typing import List
import io

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError

from etl.parsers.base import BaseParser, ParsedDocument, PageContent


class DocxParser(BaseParser):
    """
    Parser for Microsoft Word documents (.docx).
    
    Uses python-docx for text extraction including:
    - Body paragraphs
    - Tables
    - Headers and footers
    """
    
    supported_extensions = [".docx", ".doc"]
    
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse Word document and extract text.
        
        Args:
            content: DOCX file bytes
            filename: Original filename
            
        Returns:
            ParsedDocument with text and metadata
        """
        start_time = time.time()
        
        try:
            # Open document from bytes
            doc = DocxDocument(io.BytesIO(content))
        except PackageNotFoundError:
            raise ValueError("Invalid Word document format")
        
        text_parts: List[str] = []
        
        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        # Extract tables
        for table in doc.tables:
            table_text = self._extract_table_text(table)
            if table_text:
                text_parts.append(table_text)
        
        # Extract headers
        for section in doc.sections:
            header = section.header
            for para in header.paragraphs:
                if para.text.strip():
                    text_parts.insert(0, f"[Header] {para.text}")
        
        # Combine all text
        full_text = "\n\n".join(text_parts)
        full_text = self.clean_text(full_text)
        
        # Get document properties
        core_props = doc.core_properties
        
        parse_time = int((time.time() - start_time) * 1000)
        
        # Word docs don't have pages per se, create single "page"
        pages = [PageContent(
            page_number=1,
            content=full_text,
            metadata={}
        )] if full_text else []
        
        return ParsedDocument(
            full_text=full_text,
            pages=pages,
            filename=filename,
            file_type="docx",
            file_size=len(content),
            title=core_props.title,
            author=core_props.author,
            created_date=core_props.created,
            modified_date=core_props.modified,
            metadata={
                "subject": core_props.subject,
                "keywords": core_props.keywords,
                "category": core_props.category,
                "comments": core_props.comments,
                "paragraph_count": len(doc.paragraphs),
                "table_count": len(doc.tables)
            },
            parse_time_ms=parse_time
        )
    
    def _extract_table_text(self, table) -> str:
        """
        Extract text from a Word table.
        
        Formats table as text with columns separated by tabs.
        """
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append("\t".join(cells))
        
        return "\n".join(rows)
    
    async def extract_tables(self, content: bytes) -> List[List[List[str]]]:
        """
        Extract tables from Word document as structured data.
        
        Returns list of tables, where each table is a list of rows.
        """
        doc = DocxDocument(io.BytesIO(content))
        tables = []
        
        for table in doc.tables:
            table_data = []
            for row in table.rows:
                row_data = [cell.text.strip() for cell in row.cells]
                table_data.append(row_data)
            tables.append(table_data)
        
        return tables
