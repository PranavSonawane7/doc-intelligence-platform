"""
Parser Tests

Tests for document parsers.
"""

import pytest

from etl.parsers import TextParser, CSVParser
from etl.parsers.base import ParsedDocument


@pytest.mark.asyncio
async def test_text_parser(sample_text_content: bytes):
    """Test text file parsing."""
    parser = TextParser()
    result = await parser.parse(sample_text_content, "test.txt")
    
    assert isinstance(result, ParsedDocument)
    assert result.file_type == "txt"
    assert result.word_count > 0
    assert "sample document" in result.full_text


@pytest.mark.asyncio
async def test_csv_parser(sample_csv_content: bytes):
    """Test CSV file parsing."""
    parser = CSVParser()
    result = await parser.parse(sample_csv_content, "test.csv")
    
    assert isinstance(result, ParsedDocument)
    assert result.file_type == "csv"
    assert "John Doe" in result.full_text
    assert result.metadata.get("total_rows") == 4


@pytest.mark.asyncio
async def test_text_parser_encoding():
    """Test text parser handles different encodings."""
    parser = TextParser()
    
    # UTF-8 content
    utf8_content = "Hello, world! 你好世界".encode('utf-8')
    result = await parser.parse(utf8_content, "utf8.txt")
    assert "Hello" in result.full_text


@pytest.mark.asyncio
async def test_parser_empty_content():
    """Test parsers handle empty content."""
    parser = TextParser()
    result = await parser.parse(b"", "empty.txt")
    
    assert result.word_count == 0
    assert result.full_text == ""
