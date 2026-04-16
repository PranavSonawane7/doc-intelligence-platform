"""
Document Parsers

Each parser extracts text content from different file formats.
All parsers implement a common interface for consistency.
"""

from etl.parsers.base import BaseParser, ParsedDocument
from etl.parsers.pdf_parser import PDFParser
from etl.parsers.docx_parser import DocxParser
from etl.parsers.csv_parser import CSVParser
from etl.parsers.txt_parser import TextParser
from etl.parsers.log_parser import LogParser

__all__ = [
    "BaseParser",
    "ParsedDocument",
    "PDFParser",
    "DocxParser",
    "CSVParser",
    "TextParser",
    "LogParser"
]
